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
        
        sed_student = pl_module.sed_student
        
        # 檢查是否使用分階段訓練
        if not (hasattr(sed_student, 'use_staged_training') and sed_student.use_staged_training):
            return
        
        epoch = trainer.current_epoch
        
        # 檢查是否需要切換階段
        if sed_student.staged_manager.should_switch_stage(epoch):
            print(f"\n{'='*70}")
            print(f"🔄 切換到新階段！(Epoch {epoch})")
            print(f"{'='*70}\n")
            
            # 應用新階段配置
            sed_student.staged_manager.apply_stage_to_model(sed_student, epoch)
            
            # 重新配置 optimizer
            self._reconfigure_optimizers(trainer, pl_module)
    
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