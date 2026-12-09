# stage_switching_callback.py

import pytorch_lightning as pl

class StageSwitchingCallback(pl.Callback):
    """
    監控並處理 CRNN 的階段切換
    """
    
    def on_train_epoch_start(self, trainer, pl_module):
        """
        每個 epoch 開始時檢查
        """
        # 檢查 pl_module 是否有 sed_student (CRNN)
        if not hasattr(pl_module, 'sed_student'):
            return
        
        # 分階段設定掛在 DDPM 特徵抽取器（sed_student.feature）上，不是 CRNN 本身。
        # 舊版查 sed_student.use_staged_training，該屬性不存在 → 永遠 return，stage 從不切換。
        feature = getattr(pl_module.sed_student, "feature", None)
        if feature is None or not getattr(feature, "use_staged_training", False):
            return

        sed_student = feature
        epoch = trainer.current_epoch
        
        # 檢查是否需要切換階段
        if sed_student.staged_manager.should_switch_stage(epoch):
            print(f"\n{'='*70}")
            print(f"🔄 切換到新階段！(Epoch {epoch})")
            print(f"{'='*70}\n")
            
            # 應用新階段配置
            sed_student.staged_manager.apply_stage_to_model(sed_student, epoch)
            
            # 不重建 optimizer——重建會丟掉 Adam 動量與官方的 ExponentialWarmup 排程
            # （見 confs/pretrained.yaml 對 use_staged_training 的註解）。
            # DDPM 的學習率倍率由 confs/pretrained.yaml 的 opt.ddpm_lr 一次決定，
            # 透過 param group 的 lr_scale 生效，階段切換不需再動它。
            n = sum(p.numel() for p in sed_student.parameters() if p.requires_grad)
            print(f"✅ 階段已套用，DDPM 可訓練參數 {n:,}")
    
    def _reconfigure_optimizers(self, trainer, pl_module):
        """
        重新配置 optimizer
        """
        # 建立新的 optimizer
        new_optimizer_config = pl_module.configure_optimizers()
        
        # 處理返回值
        if isinstance(new_optimizer_config, dict):
            new_optimizer = new_optimizer_config['optimizer']
            new_scheduler_config = new_optimizer_config.get('lr_scheduler', None)
        elif isinstance(new_optimizer_config, (tuple, list)):
            new_optimizer = new_optimizer_config[0]
            new_scheduler_config = new_optimizer_config[1] if len(new_optimizer_config) > 1 else None
        else:
            new_optimizer = new_optimizer_config
            new_scheduler_config = None
        
        # 替換 optimizer
        trainer.optimizers = [new_optimizer]
        
        # 替換 scheduler
        if new_scheduler_config:
            if isinstance(new_scheduler_config, dict):
                scheduler = new_scheduler_config['scheduler']
            else:
                scheduler = new_scheduler_config
            
            trainer.lr_scheduler_configs = [{
                'scheduler': scheduler,
                'interval': 'epoch',
                'frequency': 1,
                'name': None
            }]
        
        print("✅ Optimizer 已重新配置\n")