"""
staged_training_manager.py

分階段訓練管理器 - 專為 PyTorch Lightning 設計
負責: 配置管理、階段切換、DiT 凍結策略
不負責：實際訓練循環（由 Lightning Trainer 處理）
"""

import yaml
from pathlib import Path
from typing import Dict, List, Optional, Tuple
import torch
from torch.optim import Adam, AdamW, SGD
from torch.optim.lr_scheduler import (
    CosineAnnealingLR, 
    OneCycleLR, 
    StepLR,
    ReduceLROnPlateau
)


class StageConfig:
    """單一訓練階段的配置"""
    
    def __init__(self, stage_dict: dict):
        self.name = stage_dict.get('name', 'unnamed_stage')
        self.start_epoch = stage_dict.get('start_epoch', 0)
        self.end_epoch = stage_dict.get('end_epoch', 100)
        
        # DiT 相關配置
        self.dit_freeze = stage_dict.get('dit_freeze', True)
        self.dit_finetune_layers = stage_dict.get('dit_finetune_layers', None)
        self.dit_dropout = stage_dict.get('dit_dropout', 0.0)
        
        # Optimizer 配置
        self.optimizer_config = stage_dict.get('optimizer', {})
        
        # Scheduler 配置
        self.scheduler_config = stage_dict.get('scheduler', {})
    
    def __repr__(self):
        return (f"StageConfig(name={self.name}, "
                f"epochs={self.start_epoch}-{self.end_epoch}, "
                f"dit_freeze={self.dit_freeze})")


class StagedTrainingManager:
    """
    分階段訓練管理器
    
    用於 PyTorch Lightning LightningModule 中：
    - 在 __init__ 中初始化
    - 在 configure_optimizers() 中取得 optimizer/scheduler
    - 在 on_epoch_start() 中更新階段
    """
    
    def __init__(self, config_path: str = None, config_dict: dict = None):
        """
        Args:
            config_path: YAML 配置檔路徑
            config_dict: 或直接傳入配置字典
        """
        if config_path and Path(config_path).exists():
            with open(config_path, 'r') as f:
                config = yaml.safe_load(f)
        elif config_dict:
            config = config_dict
        else:
            config = self._default_config()
        
        # 解析階段配置
        self.stages = [StageConfig(s) for s in config['stages']]
        self.current_stage_idx = 0
        
        # 其他配置
        self.verbose = config.get('verbose', True)
        
        if self.verbose:
            self._print_stages_summary()
    
    def _default_config(self) -> dict:
        """預設配置"""
        return {
            'stages': [
                {
                    'name': 'stage1_freeze_dit',
                    'start_epoch': 0,
                    'end_epoch': 100,
                    'dit_freeze': True,
                    'dit_finetune_layers': None,
                    'dit_dropout': 0.0,
                    'optimizer': {
                        'type': 'Adam',
                        'lr': 1e-3,
                        'weight_decay': 1e-4
                    },
                    'scheduler': {
                        'type': 'CosineAnnealingLR',
                        'T_max': 100
                    }
                },
                {
                    'name': 'stage2_finetune_last2',
                    'start_epoch': 100,
                    'end_epoch': 200,
                    'dit_freeze': False,
                    'dit_finetune_layers': 2,
                    'dit_dropout': 0.3,
                    'optimizer': {
                        'type': 'Adam',
                        'dit_lr': 1e-5,
                        'dit_weight_decay': 1e-5,
                        'other_lr': 1e-4,
                        'other_weight_decay': 1e-4
                    },
                    'scheduler': {
                        'type': 'CosineAnnealingLR',
                        'T_max': 100
                    }
                }
            ],
            'verbose': True
        }
    
    def _print_stages_summary(self):
        """列印階段摘要"""
        print("\n" + "=" * 70)
        print("📋 分階段訓練配置")
        print("=" * 70)
        for i, stage in enumerate(self.stages):
            print(f"\n階段 {i+1}: {stage.name}")
            print(f"  - Epochs: {stage.start_epoch} → {stage.end_epoch}")
            print(f"  - DiT Freeze: {stage.dit_freeze}")
            if not stage.dit_freeze:
                print(f"  - DiT Finetune Layers: {stage.dit_finetune_layers}")
                print(f"  - DiT Dropout: {stage.dit_dropout}")
        print("=" * 70 + "\n")
    
    def get_current_stage(self, current_epoch: int) -> StageConfig:
        """
        根據當前 epoch 取得對應的階段配置
        
        Args:
            current_epoch: 當前 epoch 數
            
        Returns:
            StageConfig: 當前階段配置
        """
        for stage in self.stages:
            if stage.start_epoch <= current_epoch < stage.end_epoch:
                return stage
        
        # 如果超過所有階段，返回最後一個階段
        return self.stages[-1]
    
    def should_switch_stage(self, current_epoch: int) -> bool:
        """
        檢查是否需要切換階段
        
        Args:
            current_epoch: 當前 epoch 數
            
        Returns:
            bool: 是否需要切換
        """
        current_stage = self.get_current_stage(current_epoch)
        previous_stage = self.get_current_stage(current_epoch - 1) if current_epoch > 0 else None
        
        # 如果階段改變了，就需要切換
        return previous_stage is not None and current_stage != previous_stage
    
    def apply_stage_to_model(self, model, current_epoch: int):
        """
        將當前階段的配置應用到模型
        
        Args:
            model: CRNN 模型
            current_epoch: 當前 epoch
        """
        stage = self.get_current_stage(current_epoch)
        
        if self.verbose:
            print(f"\n🔧 應用階段配置: {stage.name} (Epoch {current_epoch})")
        
        # 更新 DiT 的凍結狀態（使用 LitDiT 的新 API）
        if stage.dit_freeze:
            # 完全凍結
            model.dit.freeze_params = True
            model.dit.finetune_layers = None
            model.dit.unfreeze_layers(n_layers=0)  # 0 表示完全凍結
        else:
            # 解凍（全部或部分）
            model.dit.freeze_params = False
            model.dit.finetune_layers = stage.dit_finetune_layers

            # 特別處理 None 的情況（訓練全部）
            if stage.dit_finetune_layers is None:
                # None 表示訓練全部，需要特殊處理
                for param in model.dit.parameters():
                    param.requires_grad = True
                print(f"✅ DiT: Fully trainable (all parameters)")
            else:
                # 訓練最後 N 層
                model.dit.unfreeze_layers(n_layers=stage.dit_finetune_layers)
        
        # 更新 DiT dropout
        if hasattr(model, 'dit_dropout'):
            import torch.nn as nn
            dropout_rate = stage.dit_dropout
            model.dit_dropout = nn.Dropout(dropout_rate) if dropout_rate > 0 else nn.Identity()
        
        # 顯示參數統計
        if self.verbose:
            self._print_model_stats(model)
    
    def _print_model_stats(self, model):
        """顯示模型參數統計"""
        dit_trainable = model.dit.get_num_trainable_params()
        other_trainable = sum(p.numel() for p in model.get_other_params())
        total = dit_trainable + other_trainable
        
        print(f"📊 參數統計:")
        print(f"   - DiT trainable: {dit_trainable:,}")
        print(f"   - Other trainable: {other_trainable:,}")
        print(f"   - Total: {total:,}\n")
    
    def create_optimizer(self, model, current_epoch: int):
        """
        根據當前階段建立 optimizer
        
        Args:
            model: CRNN 模型
            current_epoch: 當前 epoch
            
        Returns:
            optimizer
        """
        stage = self.get_current_stage(current_epoch)
        opt_config = stage.optimizer_config
        opt_type = opt_config.get('type', 'Adam')
        
        # 判斷是否使用差異化學習率
        if 'dit_lr' in opt_config and 'other_lr' in opt_config:
            # 差異化學習率
            param_groups = [
                {
                    'params': model.get_other_params(),
                    'lr': opt_config['other_lr'],
                    'weight_decay': opt_config.get('other_weight_decay', 0)
                },
                {
                    'params': model.get_dit_params(),
                    'lr': opt_config['dit_lr'],
                    'weight_decay': opt_config.get('dit_weight_decay', 0)
                }
            ]
            
            if self.verbose:
                print(f"✅ Optimizer: {opt_type} (差異化學習率)")
                print(f"   - Other: lr={opt_config['other_lr']}, wd={opt_config.get('other_weight_decay', 0)}")
                print(f"   - DiT: lr={opt_config['dit_lr']}, wd={opt_config.get('dit_weight_decay', 0)}")
        else:
            # 單一學習率
            lr = opt_config.get('lr', 1e-3)
            weight_decay = opt_config.get('weight_decay', 0)
            param_groups = [{'params': model.parameters(), 'lr': lr, 'weight_decay': weight_decay}]
            
            if self.verbose:
                print(f"✅ Optimizer: {opt_type} (lr={lr}, wd={weight_decay})")
        
        # 建立 optimizer
        if opt_type == 'Adam':
            return Adam(param_groups)
        elif opt_type == 'AdamW':
            return AdamW(param_groups)
        elif opt_type == 'SGD':
            momentum = opt_config.get('momentum', 0.9)
            return SGD(param_groups, momentum=momentum)
        else:
            raise ValueError(f"Unknown optimizer type: {opt_type}")
    
    def create_scheduler(self, optimizer, current_epoch: int, steps_per_epoch: int = None):
        """
        根據當前階段建立 scheduler
        
        Args:
            optimizer: Optimizer
            current_epoch: 當前 epoch
            steps_per_epoch: 每個 epoch 的 step 數（OneCycleLR 需要）
            
        Returns:
            scheduler 或 None
        """
        stage = self.get_current_stage(current_epoch)
        sched_config = stage.scheduler_config
        
        if not sched_config:
            return None
        
        sched_type = sched_config.get('type', None)
        
        if sched_type == 'CosineAnnealingLR':
            T_max = sched_config.get('T_max', stage.end_epoch - stage.start_epoch)
            if self.verbose:
                print(f"✅ Scheduler: {sched_type} (T_max={T_max})")
            return CosineAnnealingLR(optimizer, T_max=T_max)
        
        elif sched_type == 'OneCycleLR':
            if steps_per_epoch is None:
                raise ValueError("OneCycleLR requires steps_per_epoch")
            max_lr = sched_config.get('max_lr', 1e-3)
            epochs = stage.end_epoch - stage.start_epoch
            if self.verbose:
                print(f"✅ Scheduler: {sched_type} (max_lr={max_lr})")
            return OneCycleLR(
                optimizer,
                max_lr=max_lr,
                epochs=epochs,
                steps_per_epoch=steps_per_epoch
            )
        
        elif sched_type == 'StepLR':
            step_size = sched_config.get('step_size', 30)
            gamma = sched_config.get('gamma', 0.1)
            if self.verbose:
                print(f"✅ Scheduler: {sched_type} (step_size={step_size}, gamma={gamma})")
            return StepLR(optimizer, step_size=step_size, gamma=gamma)
        
        elif sched_type == 'ReduceLROnPlateau':
            mode = sched_config.get('mode', 'min')
            factor = sched_config.get('factor', 0.1)
            patience = sched_config.get('patience', 10)
            if self.verbose:
                print(f"✅ Scheduler: {sched_type} (mode={mode}, patience={patience})")
            return ReduceLROnPlateau(optimizer, mode=mode, factor=factor, patience=patience)
        
        else:
            if self.verbose:
                print(f"✅ Scheduler: None")
            return None
    
    def get_stage_name(self, current_epoch: int) -> str:
        """取得當前階段名稱"""
        return self.get_current_stage(current_epoch).name


# ============================================
# YAML 配置範例
# ============================================

EXAMPLE_CONFIG_YAML = """
# train_config.yaml - 分階段訓練配置

stages:
  # 階段 1: 凍結 DiT
  - name: stage1_freeze_dit
    start_epoch: 0
    end_epoch: 100
    dit_freeze: true
    dit_finetune_layers: null
    dit_dropout: 0.0
    optimizer:
      type: Adam
      lr: 0.001
      weight_decay: 0.0001
    scheduler:
      type: CosineAnnealingLR
      T_max: 100
  
  # 階段 2: 解凍最後 2 層
  - name: stage2_finetune_last2
    start_epoch: 100
    end_epoch: 200
    dit_freeze: false
    dit_finetune_layers: 2
    dit_dropout: 0.3
    optimizer:
      type: Adam
      dit_lr: 0.00001
      dit_weight_decay: 0.00001
      other_lr: 0.0001
      other_weight_decay: 0.0001
    scheduler:
      type: CosineAnnealingLR
      T_max: 100

verbose: true
"""


# ============================================
# 使用範例 (在 CRNN.py 中)
# ============================================

"""
# 在 CRNN LightningModule 中使用：

class CRNN(pl.LightningModule):
    def __init__(self, ..., staged_config_path=None):
        super().__init__()
        
        # 初始化分階段訓練管理器
        self.staged_manager = StagedTrainingManager(config_path=staged_config_path)
        
        # ... 其他初始化
    
    def configure_optimizers(self):
        # 根據當前 epoch 取得 optimizer 和 scheduler
        optimizer = self.staged_manager.create_optimizer(self, self.current_epoch)
        scheduler = self.staged_manager.create_scheduler(
            optimizer, 
            self.current_epoch,
            steps_per_epoch=len(self.trainer.datamodule.train_dataloader())
        )
        
        if scheduler:
            return [optimizer], [scheduler]
        else:
            return optimizer
    
    def on_epoch_start(self):
        # 檢查是否需要切換階段
        if self.staged_manager.should_switch_stage(self.current_epoch):
            print(f"\\n🔄 切換到新階段！")
            self.staged_manager.apply_stage_to_model(self, self.current_epoch)
            
            # 重新配置 optimizer（Lightning 會自動處理）
            self.trainer.strategy.setup_optimizers(self.trainer)
"""

if __name__ == "__main__":
    # 生成範例配置檔
    with open('train_config.yaml', 'w') as f:
        f.write(EXAMPLE_CONFIG_YAML)
    print("✅ 已生成 train_config.yaml")