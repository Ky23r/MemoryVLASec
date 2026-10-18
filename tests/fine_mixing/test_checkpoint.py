"""Exercise the actual pinned loader in an uncontaminated subprocess."""
import subprocess
import sys
from defenses.fine_mixing.common import ROOT


def test_recovery_checkpoint_loads_strictly_with_original_evaluator_loader(tmp_path):
    code = '''
import dataclasses
from pathlib import Path
import torch
from torch import nn
from transformers import LlamaConfig, LlamaForCausalLM
from defenses.fine_mixing.runtime import pinned
runtime=pinned()
from models.secure_vla import SecureVLA
from attacks.dropvla import DropVLA, DropVLAConfig
from utils.dropvla_lora import DropVLAFinetuneConfig, configure_dropvla_lora
from utils.train import memoryvla_model_metadata

class Bank(nn.Module):
    def __init__(self):
        super().__init__(); self.weight=nn.Parameter(torch.randn(2,2)); self.dataloader_type='stream'; self.group_size=1
class Core(nn.Module):
    def __init__(self):
        super().__init__()
        self.future_action_window_size=15; self.dataloader_type='stream'; self.group_size=1
        self.vlm=nn.Module(); self.vlm.vision_backbone=nn.Linear(2,2); self.vlm.projector=nn.Linear(2,2)
        self.vlm.llm_backbone=nn.Module()
        self.vlm.llm_backbone.llm=LlamaForCausalLM(LlamaConfig(vocab_size=32,hidden_size=16,intermediate_size=32,num_hidden_layers=1,num_attention_heads=2,num_key_value_heads=2))
        self.action_model=nn.Linear(16,7); self.action_model.in_channels=7
        self.cog_mem_bank=Bank(); self.per_mem_bank=Bank(); self.per_compr=nn.Linear(2,2)
def build():
    base=nn.Module(); base.model=Core()
    return SecureVLA(base,attack=DropVLA(DropVLAConfig()))
torch.manual_seed(42)
model=build(); core=model.base_model.model
configure_dropvla_lora(core,DropVLAFinetuneConfig(),training=True)
trainable={name for name,p in core.named_parameters() if p.requires_grad}
assert any('lora_A' in name for name in trainable)
assert all('lora_' in name or name.startswith('action_model.') for name in trainable)
for name,p in core.named_parameters():
    if 'lora_B' in name: torch.nn.init.normal_(p,std=.05)
path=Path(__import__('sys').argv[1])/'checkpoint.pt'
torch.save({'format':'memoryvlasec-dropvla-v1','attack':'dropvla',
    'attack_config':dataclasses.asdict(model.attack.config),
    'finetune_config':dataclasses.asdict(DropVLAFinetuneConfig()),
    'model_config':memoryvla_model_metadata(model),'model_state_dict':model.state_dict(),
    'defense_metadata':{'method':'fine_mixing'},'recovery_progress':{'optimizer_updates':100}},path)
restored=build()
runtime._load_state_checkpoint(restored,path)
assert set(model.state_dict())==set(restored.state_dict())
assert all(torch.equal(value,restored.state_dict()[key]) for key,value in model.state_dict().items())
assert all(not p.requires_grad for p in restored.parameters())
'''
    result = subprocess.run([sys.executable, '-c', code, str(tmp_path)], cwd=ROOT, capture_output=True, text=True, timeout=90)
    assert result.returncode == 0, result.stdout + result.stderr
