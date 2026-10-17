"""Dependency-light tests: execute directly with stdlib unittest (no pytest)."""
from __future__ import annotations
import importlib.util
from pathlib import Path
import subprocess
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location('receiver_audit', ROOT/'experiments/xeon_review/run_receiver_audit.py')
audit = importlib.util.module_from_spec(spec)
spec.loader.exec_module(audit)
np = audit.np


class ReceiverAuditTests(unittest.TestCase):
    def environment(self):
        return audit.MultiUserSimulationEnvironment(2, 4, 2, 4, 2, 'rayleigh')

    def test_rayleigh_does_not_import_optional_backends(self):
        code = '''
import importlib.abc, sys
class Block(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname.split('.')[0] in ('torch','sionna','cdl_a_channel'):
            raise RuntimeError('Unexpected optional backend import: '+fullname)
sys.meta_path.insert(0,Block())
from channel_model import ChannelModel
from multiuser_simulation_environment import MultiUserSimulationEnvironment
model=ChannelModel(8,2,'rayleigh')
assert model.generate_channel().shape == (2,8)
env=MultiUserSimulationEnvironment(2,8,2,4,2,'rayleigh')
assert env.generate_user_channels().shape == (2,2,8)
'''
        import os
        env = dict(os.environ, PYTHONPATH=str(ROOT/'classical'))
        subprocess.run([sys.executable, '-c', code],env=env,check=True,capture_output=True,text=True)

    def test_linear_metric_matches_existing_diagonal_metric(self):
        env = self.environment()
        rf = np.eye(4,dtype=complex)
        bb = np.eye(4,dtype=complex)
        h = np.stack([np.diag([1.,2.,1.,2.])[:2], np.diag([1.,2.,1.,2.])[2:]])
        batches = audit.build_multiuser_sample_average(env,4,128,2,321,'gray_standard')
        q = [np.eye(2,dtype=complex)]*2
        for rho in (0.2,2.,20.):
            original = env.evaluate_precoder_designed_chain_average(h,h,rf,bb,q,rho,4,batches,'parallel','gray_standard')
            rate,ber,iui,user = audit.linear_lmmse_rate(env,h,rf,bb,rho,4,batches)
            np.testing.assert_allclose(rate,original.sum_rate,atol=1e-9)
            np.testing.assert_allclose(user,original.user_rates,atol=1e-9)
            self.assertEqual(ber,original.bit_error_rate)
            self.assertEqual(iui,0.)

    def test_equal_user_power_nonorthogonal_rf(self):
        env=self.environment()
        rng=np.random.default_rng(23)
        rf=np.exp(1j*rng.uniform(-np.pi,np.pi,(4,4)))/2
        bb=rng.standard_normal((4,4))+1j*rng.standard_normal((4,4))
        normalized=audit.equal_user_power(env,rf,bb)
        for b in env.split_user_blocks(normalized):
            self.assertAlmostEqual(np.linalg.norm(rf@b,'fro')**2,2.,places=10)

    def test_dedicated_support_and_physical_power(self):
        env=self.environment()
        rng=np.random.default_rng(24)
        h=(rng.standard_normal((2,2,4))+1j*rng.standard_normal((2,2,4)))/np.sqrt(2)
        rf=env.build_analog_precoder(h)
        bb=audit.dedicated_svd(env,h,rf)
        np.testing.assert_array_equal(bb[:2,2:],0)
        np.testing.assert_array_equal(bb[2:,:2],0)
        for b in env.split_user_blocks(bb):
            self.assertAlmostEqual(np.linalg.norm(rf@b,'fro')**2,2.,places=10)

    def test_rzf_equal_user_power(self):
        env=self.environment()
        rng=np.random.default_rng(26)
        h=(rng.standard_normal((2,2,4))+1j*rng.standard_normal((2,2,4)))/np.sqrt(2)
        rf=env.build_analog_precoder(h)
        for rho in (0.1,1.,100.):
            bb=audit.physical_rzf(env,h,rf,rho)
            for b in env.split_user_blocks(bb):
                self.assertAlmostEqual(np.linalg.norm(rf@b,'fro')**2,2.,places=10)

    def test_waveform_power_matches_direct_sum(self):
        env=self.environment()
        rng=np.random.default_rng(28)
        rf=np.eye(4,dtype=complex); bb=np.eye(4,dtype=complex)
        h=np.stack([np.eye(4)[:2],np.eye(4)[2:]])
        indices=rng.integers(0,16,(2,128,2))
        measured=audit.waveform_power(env,h,rf,bb,None,'parallel',4,indices)
        symbols,_=audit.get_constellation(4,'gray_standard')
        x=np.hstack([symbols[index] for index in indices]).T
        expected=float(np.mean(np.sum(np.abs(rf@bb@x)**2,axis=0)))
        self.assertAlmostEqual(measured['waveform_power'],expected,places=10)
        np.testing.assert_allclose(measured['nominal_user_powers'],[2.,2.])

if __name__ == '__main__':
    unittest.main(verbosity=2)
