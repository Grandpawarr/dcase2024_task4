# staged_manager.py

class StagedManager:
    """
    管理分階段訓練配置 - 支持獨立 config 格式
    """
    def __init__(self, stages_config):
        """
        Args:
            stages_config: list of dict, 每個 dict 包含:
                - name: str, 階段名稱
                - start_epoch: int, 階段起始 epoch
                - end_epoch: int, 階段結束 epoch
                - ddpm_freeze: bool, 是否凍結 DIT/DDPM
                - ddpm_finetune_layers: int (optional), 微調最後幾層
                - ddpm_dropout: float (optional), dropout rate
                - optimizer: dict (optional)
                    - lr: float
        """
        self.stages = stages_config
        self.current_stage_idx = 0
        
        # 驗證配置
        if not self.stages:
            raise ValueError("stages_config 不能為空")
        if self.stages[0]['start_epoch'] != 0:
            raise ValueError("第一個階段必須從 epoch 0 開始")
        
        # 驗證階段連續性
        for i in range(len(self.stages) - 1):
            if self.stages[i]['end_epoch'] + 1 != self.stages[i + 1]['start_epoch']:
                raise ValueError(
                    f"階段不連續: {self.stages[i]['name']} (end={self.stages[i]['end_epoch']}) "
                    f"和 {self.stages[i+1]['name']} (start={self.stages[i+1]['start_epoch']})"
                )
        
        print(f"✅ StagedManager 初始化完成，共 {len(self.stages)} 個階段")
        for i, stage in enumerate(self.stages):
            print(f"   階段 {i}: {stage['name']} (Epoch {stage['start_epoch']}-{stage['end_epoch']})")
            print(f"      - ddpm_freeze: {stage.get('ddpm_freeze', True)}")
            if 'ddpm_finetune_layers' in stage:
                print(f"      - ddpm_finetune_layers: {stage['ddpm_finetune_layers']}")
            if 'optimizer' in stage:
                print(f"      - lr: {stage['optimizer'].get('lr', 'N/A')}")
    
    def should_switch_stage(self, current_epoch):
        """
        判斷是否應該切換到下一個階段
        
        Args:
            current_epoch: int, 當前 epoch
            
        Returns:
            bool: 是否應該切換
        """
        # 檢查是否到達當前階段的結束
        current_stage = self.stages[self.current_stage_idx]
        
        # 如果超過當前階段的 end_epoch，且還有下一階段
        if current_epoch > current_stage['end_epoch']:
            if self.current_stage_idx < len(self.stages) - 1:
                # 檢查下一階段是否應該開始
                next_stage = self.stages[self.current_stage_idx + 1]
                if current_epoch >= next_stage['start_epoch']:
                    self.current_stage_idx += 1
                    return True
        
        return False
    
    def get_current_stage(self, current_epoch=None):
        """
        獲取當前階段配置
        
        Args:
            current_epoch: int (optional), 當前 epoch，用於確定階段
            
        Returns:
            dict: 當前階段配置
        """
        if current_epoch is None:
            return self.stages[self.current_stage_idx]
        
        # 根據 epoch 查找對應階段
        for stage in self.stages:
            if stage['start_epoch'] <= current_epoch <= stage['end_epoch']:
                return stage
        
        # 如果超出所有階段範圍，返回最後一個階段
        return self.stages[-1]
    
    def apply_stage_to_model(self, model, current_epoch):
        """
        應用階段配置到模型
        
        Args:
            model: LitDDPM 實例
            current_epoch: 當前 epoch
        """
        stage = self.get_current_stage(current_epoch)
        
        print(f"\n{'='*70}")
        print(f"📍 應用階段配置: {stage['name']} (Epoch {current_epoch})")
        print(f"   Epoch 範圍: {stage['start_epoch']}-{stage['end_epoch']}")
        print(f"{'='*70}\n")
        
        # 1. 處理凍結策略
        ddpm_freeze = stage.get('ddpm_freeze', True)

        if ddpm_freeze:
            # 完全凍結
            model._freeze_all()
        elif stage.get('ddpm_unfreeze') == 'encoder_mid':
            # 只解凍能影響 block[3] 的參數（downs + mid）；ups/final 拿不到梯度
            model._unfreeze_encoder_mid()
        elif 'ddpm_finetune_layers' in stage:
            model._unfreeze_last_n_layers(stage['ddpm_finetune_layers'])
        else:
            # 全部解凍
            model._unfreeze_all()
        
        # 2. 處理 dropout（如果有）
        if 'ddpm_dropout' in stage:
            dropout_rate = stage['ddpm_dropout']
            model._set_dropout(dropout_rate)
            print(f"   Dropout: {dropout_rate}")