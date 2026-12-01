import pytest

torch=pytest.importorskip('torch')
pytest.importorskip('transformers')
from transformers import BertConfig, BertModel
from toxicity.model import MultiHead, masked_loss

def test_multihead_and_missing_label_gradient():
    model=MultiHead(BertModel(BertConfig(vocab_size=32,hidden_size=16,num_hidden_layers=1,num_attention_heads=2,intermediate_size=32)))
    c,m=model(torch.tensor([[1,2,3]]),torch.ones(1,3,dtype=torch.long))
    assert c.shape==(1,3) and m.shape==(1,6)
    m.retain_grad();c.retain_grad()
    loss=masked_loss(c,m,torch.tensor([-1]),torch.tensor([[1.,-1,-1,-1,-1,-1]]))
    loss.backward();assert m.grad[0,1:].abs().sum()==0 and c.grad.abs().sum()==0

def test_all_unknown_loss_zero():
    c=torch.randn(2,3,requires_grad=True);m=torch.randn(2,6,requires_grad=True)
    loss=masked_loss(c,m,torch.tensor([-1,-1]),torch.full((2,6),-1.))
    assert loss.item()==0;loss.backward()

def test_class_head_receives_gradient():
    c=torch.randn(2,3,requires_grad=True);m=torch.randn(2,6,requires_grad=True)
    masked_loss(c,m,torch.tensor([0,2]),torch.full((2,6),-1.)).backward()
    assert c.grad.abs().sum()>0 and m.grad.abs().sum()==0
