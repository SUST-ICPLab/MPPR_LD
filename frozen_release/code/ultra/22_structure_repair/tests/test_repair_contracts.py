"""Synthetic checks of candidate rejection and paired-loss gradient plumbing."""
import sys
import unittest
from pathlib import Path
sys.dont_write_bytecode=True
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
import numpy as np
import pandas as pd
import torch
from repair_decoder_trial import full_loss, gates
from repair_gated_trial import BoundaryAdapter,make_gate,expanded_gates
from independent_boundary_metrics import compare_contours,otsu_contour
from repair_sideaware_trial import SideAwareAdapter
from repair_gradient_trial import boundary_gradient_l1
from repair_geometry_trial import GeometryAdapter


class RepairContracts(unittest.TestCase):
    def test_geometry_zero_padding_preserves_control_and_has_local_effect(self):
        torch.manual_seed(29)
        base=torch.nn.Conv3d(24,1,3,padding=1)
        old=SideAwareAdapter(base);new=GeometryAdapter(base)
        with torch.no_grad():
            old.delta.weight.normal_(0,.01);old.delta.bias.normal_(0,.01)
            new.delta.weight[:,:24].copy_(old.delta.weight);new.delta.bias.copy_(old.delta.bias)
        feature=torch.randn(1,24,8,8,8);gate=torch.zeros(1,1,8,8,8);gate[:,:,1:3]=1;gate[:,:,-3:-1]=-.5
        # Different convolution input widths can select different kernels, so
        # require FP32 tolerance plus exact zero protection, not bitwise parity.
        torch.testing.assert_close(new(feature,gate),old(feature,gate),rtol=1e-5,atol=1e-6)
        before=new(feature,gate).detach()
        with torch.no_grad():new.delta.weight[:,24,1,1,1]=.1
        after=new(feature,gate)
        self.assertTrue(torch.equal(before[gate==0],after[gate==0]))
        self.assertGreater(float((before-after).abs().max()),0)
        after.sum().backward()
        self.assertGreater(float(new.delta.weight.grad[:,24].abs().sum()),0)
        self.assertEqual(sum(p.numel() for p in new.delta.parameters()),1352)

    def test_local_derivative_loss_matches_target_and_stays_in_region(self):
        torch.manual_seed(19)
        target=torch.randn(1,1,8,8,8)
        mask=torch.zeros_like(target);mask[:,:,2:6,2:6,2:6]=1
        self.assertEqual(float(boundary_gradient_l1(target,target,mask)),0.)
        pred=torch.zeros_like(target,requires_grad=True)
        loss=boundary_gradient_l1(pred,target,mask);loss.backward()
        self.assertGreater(float(loss),0.)
        self.assertTrue(torch.isfinite(pred.grad).all())
        self.assertTrue((pred.grad[mask==0]==0).all())
        self.assertGreater(float(pred.grad.abs().sum()),0.)
        # Constant intensity offsets do not masquerade as boundary sharpening.
        self.assertLess(float(boundary_gradient_l1(target+.2,target,mask)),1e-6)

    def test_sideaware_adapter_separates_sign_and_preserves_zero_gate(self):
        base=torch.nn.Conv3d(24,1,3,padding=1)
        torch.nn.init.zeros_(base.weight);torch.nn.init.zeros_(base.bias)
        model=SideAwareAdapter(base);feature=torch.zeros(1,24,8,8,8)
        gate=torch.zeros(1,1,8,8,8);gate[:,:,:2]=1;gate[:,:,-2:]=-1
        self.assertEqual(sum(p.numel() for p in model.delta.parameters()),1298)
        self.assertTrue(torch.equal(model(feature,gate),torch.zeros_like(gate)))
        with torch.no_grad():model.delta.bias.copy_(torch.tensor([.03,-.03]))
        output=model(feature,gate)
        self.assertTrue((output[gate>0]>0).all());self.assertTrue((output[gate<0]<0).all())
        self.assertTrue((output[gate==0]==0).all())
        output[gate>0].sum().backward()
        self.assertGreater(float(model.delta.bias.grad[0]),0)
        self.assertEqual(float(model.delta.bias.grad[1]),0.)

    def test_independent_contour_distance_detects_known_shift(self):
        x=np.zeros((24,24,24),dtype=bool);x[6:18,6:18,6:18]=True
        same=compare_contours(x,x)
        self.assertEqual(same['independent_asd_vox'],0.)
        self.assertEqual(same['independent_dice'],1.)
        shifted=compare_contours(np.roll(x,2,axis=0),x)
        self.assertGreater(shifted['independent_asd_vox'],0.)
        self.assertEqual(shifted['independent_hd95_vox'],2.)
        contour,_=otsu_contour(x.astype(np.float32)*2-1)
        self.assertGreater(compare_contours(contour,x)['independent_dice'],.99)

    def tables(self):
        pair=[];gen=[]
        for source in ['a','b','c']:
            for arm in ['B0','B1_original','B3_boundary']:
                candidate=arm=='B3_boundary'
                pair.append(dict(source=source,arm=arm,boundary_l1=.08 if candidate else .1,
                    global_l1=.1,lesion_l1=.1,interior_l1=.1))
                gen.append(dict(source=source,arm=arm,boundary_excess=.08 if candidate else .1,
                    support_delta=.1,lesion_contrast=.2,interior_diversity=.1,
                    condition_lesion_delta=.1,condition_outside_delta=.1))
        return pd.DataFrame(pair),pd.DataFrame(gen)

    def test_improvement_cannot_hide_lesion_damage_or_diversity_collapse(self):
        p,g=self.tables()
        self.assertTrue(gates(p,g,'B3_boundary')['pass'])
        p.loc[p.arm=='B3_boundary','lesion_l1']=.12
        self.assertFalse(gates(p,g,'B3_boundary')['pass'])
        p,g=self.tables();g.loc[g.arm=='B3_boundary','interior_diversity']=.01
        self.assertFalse(gates(p,g,'B3_boundary')['pass'])

    def test_missing_sources_and_nonfinite_metrics_fail_closed(self):
        p,g=self.tables()
        with self.assertRaisesRegex(RuntimeError,'Unpaired'):gates(p.iloc[:-1],g,'B3_boundary')
        p.loc[0,'global_l1']=np.nan
        with self.assertRaisesRegex(RuntimeError,'Non-finite'):gates(p,g,'B3_boundary')

    def test_expanded_checks_reject_a_worst_case_hidden_by_median(self):
        p,g=self.tables()
        for metric in ['independent_asd_vox','independent_hd95_vox','outer_absolute_error']:
            g[metric]=np.where(g.arm=='B3_boundary',.08,.1)
        self.assertTrue(expanded_gates(p,g)['pass'])
        p.loc[(p.source=='a')&(p.arm=='B3_boundary'),'lesion_l1']=.2
        self.assertTrue(gates(p,g,'B3_boundary')['pass'])
        result=expanded_gates(p,g)
        self.assertFalse(result['pass'])
        self.assertFalse(result['checks']['paired_lesion_l1_worst_preserved'])
        self.assertFalse(result['checks']['paired_lesion_l1_failure_count_preserved'])

    def test_boundary_term_backpropagates_only_to_selected_head(self):
        torch.manual_seed(7);torch.set_num_threads(2)
        feature=torch.randn(1,24,8,8,8)
        head=torch.nn.Conv3d(24,1,3,padding=1)
        target=torch.zeros(1,1,8,8,8)
        lesion=torch.zeros_like(target);lesion[:,:,3:5,3:5,3:5]=1
        boundary=torch.zeros_like(target);boundary[:,:,:2]=1
        batch=dict(target=target,lesion=lesion,boundary=boundary,far=1-boundary,interior=1-lesion)
        pred=torch.tanh(head(feature))
        b2,_=full_loss(pred,batch,'B2_background');b3,_=full_loss(pred,batch,'B3_boundary')
        actual=torch.autograd.grad(b3-b2,pred,retain_graph=True)[0]
        expected=torch.sign(pred-target)*boundary/boundary.sum()
        torch.testing.assert_close(actual,expected)
        b3.backward()
        self.assertIsNone(feature.grad)
        self.assertTrue(torch.isfinite(head.weight.grad).all())
        self.assertGreater(float(head.weight.grad.abs().sum()),0)

    def test_gated_adapter_identity_and_exact_protection_after_update(self):
        torch.manual_seed(13)
        support=np.zeros((20,20,20),dtype=bool);support[3:17,3:17,3:17]=True
        lesion=np.zeros_like(support);lesion[3:5,8:10,8:10]=True
        g=make_gate(support,lesion)
        self.assertFalse(g[lesion].any());self.assertTrue((g>0).any())
        self.assertEqual(float(g[10,10,10]),0.)
        feature=torch.randn(1,24,20,20,20)
        base=torch.nn.Conv3d(24,1,3,padding=1);model=BoundaryAdapter(base)
        gate=torch.from_numpy(g)[None,None];baseline=torch.tanh(base(feature))
        torch.testing.assert_close(model(feature,gate),baseline,rtol=0,atol=0)
        optim=torch.optim.SGD(model.delta.parameters(),lr=.1)
        loss=model(feature,gate).square().mean();loss.backward();optim.step()
        output=model(feature,gate)
        self.assertTrue(torch.equal(output[gate==0],baseline[gate==0]))
        self.assertGreater(float((output-baseline).abs().max()),0)
        self.assertLessEqual(float((output-baseline).abs().max()),.150001)
        self.assertTrue(all(p.grad is None for p in model.base.parameters()))


if __name__=='__main__':unittest.main()
