"""
Sound Event Bounding Boxes (SEBBs) post-processing utilities
"""

import numpy as np
import pandas as pd
from sebbs import csebbs
from sebbs.utils import sed_scores_from_sebbs

# SEBBs 預設參數
SEBBS_DEFAULT_PARAMS = {
    'step_filter_length': 0.48,
    'merge_threshold_abs': 0.2,
    'merge_threshold_rel': 2.0
}


class SEBBsPostProcessor:
    """SEBBs 後處理器"""

    def __init__(self, params=None):
        """
        初始化 SEBBs 後處理器
        Args:
            params: dict, SEBBs 參數，如果為 None 則使用預設值
        """
        if params is None:
            params = SEBBS_DEFAULT_PARAMS

        self.params = params
        self.predictor = csebbs.CSEBBsPredictor(
            step_filter_length=params['step_filter_length'],
            merge_threshold_abs=params['merge_threshold_abs'],
            merge_threshold_rel=params['merge_threshold_rel']
        )

    def process(self, pred_scores, class_names, sample_rate, hop_size, net_pooling=1):
        """
        對預測分數應用 SEBBs 後處理（change-point detection + merge），
        回傳每個 SEBB 及其 confidence；是否採用某個 operating point 交給呼叫端
        （見 events_to_decisions / events_to_sed_scores）。

        Args:
            pred_scores: numpy array [time_steps, n_classes]
            class_names: list of str
            sample_rate:  int，音檔取樣率
            hop_size:     int，STFT hop length（樣本數）
            net_pooling:  int，CNN 對時間軸的 pooling 倍率。pred_scores 每一幀實際涵蓋
                          hop_size/sample_rate*net_pooling 秒，須與
                          desed_task.utils.encoder.ManyHotEncoder._frame_to_time 的
                          換算方式一致，否則事件時間軸會錯位。

        Returns:
            list of [event_label, onset, offset, confidence]
        """
        n_frames, n_classes = pred_scores.shape
        hop_sec = hop_size * net_pooling / sample_rate

        # 手動建立，確保 onset/offset 欄位存在且連續
        scores_df = pd.DataFrame(pred_scores, columns=class_names)
        scores_df.insert(0, 'onset',  np.arange(n_frames) * hop_sec)
        scores_df.insert(1, 'offset', np.arange(1, n_frames + 1) * hop_sec)

        sebbs_output = self.predictor.predict(
            scores={'audio': scores_df},
            return_sed_scores=False
        )

        if 'audio' not in sebbs_output:
            return []

        return [
            [event_label, float(onset), float(offset), float(confidence)]
            for onset, offset, event_label, confidence in sebbs_output['audio']
        ]

    @staticmethod
    def events_to_decisions(events, threshold):
        """
        依 operating point（threshold）篩選 SEBB，回傳 [event_label, onset, offset]
        給 psds_eval / sed_eval 這類「離散事件表」的 backend 使用。
        """
        return [
            [event_label, onset, offset]
            for event_label, onset, offset, confidence in events
            if confidence > threshold
        ]

    @staticmethod
    def events_to_sed_scores(events, class_names, audio_duration):
        """
        把 SEBB 事件轉回連續分數曲線（SEBB 內為常數 confidence，之外為 -inf），
        給官方 sed_scores_eval backend（PSDS1/PSDS2/mpAUC）用，讓它自己掃過所有
        operating point，而不是只看單一固定門檻篩出的事件表。
        """
        sebbs_tuples = [
            (onset, offset, event_label, confidence)
            for event_label, onset, offset, confidence in events
        ]
        return sed_scores_from_sebbs(
            sebbs_tuples, sound_classes=class_names, audio_duration=audio_duration
        )
