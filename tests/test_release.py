import unittest
from types import SimpleNamespace
import torch
from clasp.scoring import readability, select_tokens
from clasp.clasp import install_clasp, uninstall_clasp, _n01
from clasp.metrics import evaluate

class ScoringTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(42)
        self.x=torch.randn(2,576,8)
        self.a=torch.rand(2,576)
        self.r=torch.rand(2,576)

    def test_paper_budgets_and_raster_order(self):
        for ratio,k in ((.25,144),(.1,57),(.05,28),(1,576)):
            kept,idx=select_tokens(self.x,self.a,self.r,ratio)
            self.assertEqual(kept.shape,(2,k,8))
            self.assertTrue(torch.all(idx[:,1:]>idx[:,:-1]))
            self.assertTrue(torch.equal(kept,self.x.gather(1,idx[:,:,None].expand(-1,-1,8))))

    def test_constant_readability_preserves_cls(self):
        _,idx=select_tokens(self.x,self.a,torch.ones_like(self.r),.1)
        self.assertTrue(torch.equal(idx,self.a.topk(57).indices.sort().values))

    def test_nonconstant_parity_with_archive(self):
        def old(x):
            return (x-x.min(-1,keepdim=True).values)/(x.max(-1,keepdim=True).values-x.min(-1,keepdim=True).values+1e-6)
        score=old(self.a)*old(self.r)
        _,idx=select_tokens(self.x,self.a,self.r,.1)
        self.assertTrue(torch.equal(idx,score.topk(57).indices.sort().values))

    def test_readability_positive_scaling_invariance(self):
        v=torch.randn(16,8)
        self.assertTrue(torch.allclose(readability(self.x,v),readability(self.x*7,v),atol=1e-6))

    def test_all_constant_finite(self):
        kept,_=select_tokens(self.x,torch.ones_like(self.a),torch.ones_like(self.r),.05)
        self.assertTrue(torch.isfinite(kept).all())

    def test_invalid_inputs(self):
        for ratio in (0,-.1,1.1):
            with self.assertRaises(ValueError): select_tokens(self.x,self.a,self.r,ratio)
        with self.assertRaises(ValueError): select_tokens(self.x,self.a[:,:10],self.r,.1)
        with self.assertRaises(ValueError): select_tokens(self.x,self.a,self.r*float('nan'),.1)

class FakeTower(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.is_loaded=True; self.select_feature='patch'; self.select_layer=-1
        self.device=torch.device('cpu'); self.dtype=torch.float32
    def vision_tower(self,images,**kwargs):
        batch=images.shape[0]
        h=torch.arange(17*8,dtype=torch.float32).reshape(1,17,8).expand(batch,-1,-1)/100
        a=torch.zeros(batch,2,17,17)
        a[:,:,0,1:]=torch.arange(16,dtype=torch.float32)
        return SimpleNamespace(hidden_states=[h],attentions=[a])
    def forward(self,images):
        return self.vision_tower(images).hidden_states[-1][:,1:]

class FakeModel:
    def __init__(self):
        self.tower=FakeTower()
        self.inner=SimpleNamespace(mm_projector=torch.nn.Linear(8,12), embed_tokens=torch.nn.Embedding(20,12))
    def get_vision_tower(self): return self.tower
    def get_model(self): return self.inner

class AdapterTests(unittest.TestCase):
    def test_install_batch_list_restore(self):
        model=FakeModel(); original=model.tower.forward
        images=torch.randn(2,3,4,4)
        install_clasp(model,.25,total_patches=16)
        self.assertEqual(model.tower(images).shape,(2,4,8))
        results=model.tower([images[0],images[1]])
        self.assertEqual([x.shape for x in results],[(1,4,8),(1,4,8)])
        with self.assertRaises(RuntimeError): install_clasp(model,total_patches=16)
        uninstall_clasp(model)
        self.assertEqual(model.tower.forward,original)
        self.assertEqual(model.tower(images).shape,(2,16,8))
        uninstall_clasp(model)

    def test_adapter_matches_tensor_api(self):
        model=FakeModel(); images=torch.randn(2,3,4,4)
        out=model.tower.vision_tower(images)
        x=out.hidden_states[-1][:,1:]
        a=out.attentions[-1].mean(1)[:,0,1:]
        rho=readability(model.inner.mm_projector(x),model.inner.embed_tokens.weight)
        expected,_=select_tokens(x,a,rho,.25)
        install_clasp(model,.25,total_patches=16)
        self.assertTrue(torch.equal(model.tower(images),expected))
        uninstall_clasp(model)

    def test_patch_count_mismatch(self):
        model=FakeModel(); install_clasp(model,total_patches=576)
        with self.assertRaises(ValueError): model.tower(torch.randn(1,3,4,4))
        uninstall_clasp(model)

    def test_unsupported_mode_has_no_side_effect(self):
        model=FakeModel()
        with self.assertRaises(ValueError): install_clasp(model,mode='invalid')
        self.assertFalse(hasattr(model.tower,'_orig_forward'))

class MetricTests(unittest.TestCase):
    def test_open_closed(self):
        result=evaluate([dict(id=1,answer='left lung',prediction='left'),
                         dict(id=2,answer='yes',prediction='Yes, there is a finding.'),
                         dict(id=3,answer='no',prediction='yes')])
        self.assertEqual(result['open_token_recall_pct'],50)
        self.assertEqual(result['closed_accuracy_pct'],50)
        self.assertEqual(result['n'],3)
    def test_errors_never_silently_dropped(self):
        with self.assertRaises(ValueError): evaluate([dict(id=1,error='failed')])
    def test_duplicate_and_empty_rejected(self):
        row=dict(id=1,answer='yes',prediction='yes')
        with self.assertRaises(ValueError): evaluate([row,row])
        with self.assertRaises(ValueError): evaluate([])

if __name__ == '__main__': unittest.main()
