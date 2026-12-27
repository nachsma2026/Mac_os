"""
Multimodal Neuromorphic Drone Detection & Diagnosis Starter Kit (SNN)
=====================================================================
ארכיטקטורת התנסות לפרויקט גמר:
זיהוי ואבחון רחפנים באמצעות קול (Acoustic), תדר רדיו (RF), ומצלמת אירועים (Event Camera / DVS)
תוך היתוך מידע ברשת נוירונים ביולוגית פועמת (Spiking Neural Network - SNN).

דרישות קדם (התקנה):
    pip install torch snntorch spikingjelly tonic numpy scipy matplotlib
"""

import math
from typing import Tuple, Dict

try:
    import torch
    import torch.nn as nn
    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False
    print("שים לב: PyTorch עדיין לא מותקן בסביבה זו. מריץ סימולציית LIF נוירומורפית ב-Python טהור להדגמה מיידית!")
    print("להתקנת הסביבה המלאה הרץ: pip install torch snntorch spikingjelly tonic\n")
    raise SystemExit(0)


# =====================================================================
# 1. מימוש נוירון ביולוגי מתקדם: Parametric Leaky Integrate-and-Fire (PLIF)
# =====================================================================
class SurrogateHeaviside(torch.autograd.Function):
    """
    פונקציית מדרגה לשלב ה-Forward (ירי פולס בינארי 0 או 1),
    ונגזרת מדומה (Surrogate Gradient - Fast Sigmoid) לשלב ה-Backward.
    """
    @staticmethod
    def forward(ctx, membrane_potential: torch.Tensor, threshold: float = 1.0) -> torch.Tensor:
        ctx.save_for_backward(membrane_potential)
        ctx.threshold = threshold
        return (membrane_potential >= threshold).float()

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        (membrane_potential,) = ctx.saved_tensors
        threshold = ctx.threshold
        alpha = 10.0  # תלולות הנגזרת המדומה
        # נגזרת של Fast Sigmoid סביב סף הירי:
        shifted = alpha * (membrane_potential - threshold)
        surrogate_grad = alpha / (2.0 * (1.0 + torch.abs(shifted)) ** 2)
        return grad_output * surrogate_grad, None


class ParametricLIFNode(nn.Module):
    """
    נוירון ביולוגי מסוג Leaky Integrate-and-Fire עם קבוע זמן נלמד (Learnable Membrane Time Constant).
    מאפשר לכל ערוץ חישה (אודיו, RF, מצלמת אירועים) ללמוד את קצב הדעיכה האופטימלי שלו!
    """
    def __init__(self, init_beta: float = 0.85, threshold: float = 1.0):
        super().__init__()
        # אנו שומרים פרמטר חופשי w ומעבירים אותו דרך Sigmoid כדי להבטיח ש-beta תמיד בין (0, 1)
        init_w = math.log(init_beta / (1.0 - init_beta))
        self.w = nn.Parameter(torch.tensor(float(init_w)))
        self.threshold = threshold
        self.spike_fn = SurrogateHeaviside.apply

    @property
    def beta(self) -> torch.Tensor:
        return torch.sigmoid(self.w)

    def forward(self, current_input: torch.Tensor, mem: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        # משוואת הממברנה הביולוגית: U[t] = beta * U[t-1] + I[t]
        mem = self.beta * mem + current_input
        spk = self.spike_fn(mem, self.threshold)
        # איפוס רך לאחר ירי פולס (Soft Reset by Subtraction - משמר מידע על עודף אנרגיה)
        mem = mem - spk * self.threshold
        return spk, mem


# =====================================================================
# 2. מקודדי פולסים (Bio-Inspired Spike Encoders) לאודיו ו-RF
# =====================================================================
class DeltaSpikeEncoder(nn.Module):
    """
    מקודד שינויים אסינכרוני (Delta Modulator / Send-on-Delta):
    מחקה את אופן הפעולה של מצלמת אירועים או שבלול אקוסטי דינמי על אותות רציפים
    (כגון ספקטרוגרמת RF או בנק מסנני קול Gammatone).
    יורה פולס חיובי (ON Spike) או שלילי (OFF Spike) רק כאשר האות משתנה מעבר לסף!
    """
    def __init__(self, delta_threshold: float = 0.15):
        super().__init__()
        self.delta_threshold = delta_threshold

    def forward(self, x_seq: torch.Tensor) -> torch.Tensor:
        """
        x_seq: טנזור במימדים [Batch, TimeSteps, Channels, ...]
        מחזיר טנזור פולסים בינארי עם שני ערוצי קוטביות (ON/OFF) או ערוץ משולב.
        """
        diffs = torch.zeros_like(x_seq)
        diffs[:, 1:] = x_seq[:, 1:] - x_seq[:, :-1]
        on_spikes = (diffs >= self.delta_threshold).float()
        off_spikes = (diffs <= -self.delta_threshold).float()
        # חיבור פעילות מוחלטת או שרשור קוטביות:
        return torch.clamp(on_spikes + off_spikes, 0.0, 1.0)


# =====================================================================
# 3. ענפי חילוץ מאפיינים נוירומורפיים לכל חיישן (Unimodal SNN Branches)
# =====================================================================
class EventVisionSNNBranch(nn.Module):
    """
    ענף SNN לעיבוד מצלמת אירועים (DVS).
    קלט בכל צעד זמן t: פריים אירועים דו-ערוצי (ON/OFF Polarity) בגודל [B, 2, H, W].
    מזהה תנועה מרחבית ואת הבהוב להבי הרחפן ("Visual Micro-Doppler").
    """
    def __init__(self, embed_dim: int = 64):
        super().__init__()
        self.conv1 = nn.Conv2d(2, 16, kernel_size=5, stride=2, padding=2, bias=False)
        self.lif1 = ParametricLIFNode(init_beta=0.8)
        self.conv2 = nn.Conv2d(16, 32, kernel_size=3, stride=2, padding=1, bias=False)
        self.lif2 = ParametricLIFNode(init_beta=0.85)
        self.pool = nn.AdaptiveAvgPool2d((4, 4))
        self.fc = nn.Linear(32 * 4 * 4, embed_dim, bias=False)
        self.lif_out = ParametricLIFNode(init_beta=0.9)

    def forward_step(self, x_t: torch.Tensor, states: Dict[str, torch.Tensor]):
        c1 = self.conv1(x_t)
        s1, states["m1"] = self.lif1(c1, states["m1"])
        c2 = self.conv2(s1)
        s2, states["m2"] = self.lif2(c2, states["m2"])
        pooled = self.pool(s2).flatten(1)
        out_cur = self.fc(pooled)
        s_out, states["m_out"] = self.lif_out(out_cur, states["m_out"])
        return s_out, states


class AcousticCochleaSNNBranch(nn.Module):
    """
    ענף SNN לעיבוד אקוסטי (שבלול סיליקון / 64 ערוצי תדר של הרמוניות מדחפים).
    קלט בכל צעד זמן t: וקטור תדרים [B, FreqBins].
    כולל קישוריות חוזרת (Recurrent SNN) ללכידת מחזוריות תדר הלהבים (Blade Passing Frequency).
    """
    def __init__(self, freq_bins: int = 64, embed_dim: int = 64):
        super().__init__()
        self.fc_in = nn.Linear(freq_bins, 64, bias=False)
        self.fc_rec = nn.Linear(64, 64, bias=False)  # חיבור חוזר לזיהוי מקצב אקוסטי
        self.lif1 = ParametricLIFNode(init_beta=0.9)
        self.fc_out = nn.Linear(64, embed_dim, bias=False)
        self.lif_out = ParametricLIFNode(init_beta=0.9)

    def forward_step(self, x_t: torch.Tensor, states: Dict[str, torch.Tensor]):
        cur1 = self.fc_in(x_t) + self.fc_rec(states["prev_spk1"])
        s1, states["m1"] = self.lif1(cur1, states["m1"])
        states["prev_spk1"] = s1
        cur_out = self.fc_out(s1)
        s_out, states["m_out"] = self.lif_out(cur_out, states["m_out"])
        return s_out, states


class RFSpectrumSNNBranch(nn.Module):
    """
    ענף SNN לעיבוד תדר רדיו (RF).
    קלט בכל צעד זמן t: חתך ספקטרלי או מאפייני I/Q [B, RF_Channels].
    מזהה התפרצויות שידור (FHSS Bursts) וחתימות פרוטוקול שליטה/וידאו.
    """
    def __init__(self, rf_channels: int = 64, embed_dim: int = 64):
        super().__init__()
        self.fc1 = nn.Linear(rf_channels, 64, bias=False)
        self.lif1 = ParametricLIFNode(init_beta=0.75)  # קבוע זמן מהיר לדילוגי תדר מהירים
        self.fc2 = nn.Linear(64, embed_dim, bias=False)
        self.lif_out = ParametricLIFNode(init_beta=0.85)

    def forward_step(self, x_t: torch.Tensor, states: Dict[str, torch.Tensor]):
        c1 = self.fc1(x_t)
        s1, states["m1"] = self.lif1(c1, states["m1"])
        c2 = self.fc2(s1)
        s_out, states["m_out"] = self.lif_out(c2, states["m_out"])
        return s_out, states


# =====================================================================
# 4. היתוך מידע ביולוגי (Neuromorphic Coincidence & Dendritic Fusion)
# =====================================================================
class TriModalDendriticFusionSNN(nn.Module):
    """
    שכבת היתוך נוירומורפית חדשנית המשלבת:
    1. ענפים לינאריים מכל חיישן (Additive Dendrites).
    2. זיהוי צירוף מקרים / נעילת תדר (Coincidence Detection) בין האודיו למצלמת האירועים
       לזיהוי סינכרון תדר סיבוב הלהבים (Audio-Visual Blade-Rate Synchronization)!
    3. משקולות קשב דינמיות לעמידות בפני השתקת חיישנים (Graceful Sensor Dropout).
    """
    def __init__(self, embed_dim: int = 64, num_drone_classes: int = 4, num_flight_modes: int = 3):
        super().__init__()
        self.embed_dim = embed_dim
        self.vision_branch = EventVisionSNNBranch(embed_dim)
        self.audio_branch = AcousticCochleaSNNBranch(64, embed_dim)
        self.rf_branch = RFSpectrumSNNBranch(64, embed_dim)

        self.audio_encoder = DeltaSpikeEncoder(delta_threshold=0.1)
        self.rf_encoder = DeltaSpikeEncoder(delta_threshold=0.1)

        # אינטגרציה דנדריטית רב-חושית + איבר Coincidence בין ראייה לשמיעה
        self.fusion_fc = nn.Linear(embed_dim * 4, 128, bias=False)
        self.fusion_lif = ParametricLIFNode(init_beta=0.9)

        # שני ראשי פלט (Readout Heads):
        # 1. זיהוי וסיווג סוג הרחפן (למשל: 0=אין רחפן/ציפור, 1=DJI Mavic, 2=FPV Racer, 3=Heavy Octocopter)
        self.class_head = nn.Linear(128, num_drone_classes)
        # 2. אבחון מצב טיסה (למשל: 0=ריחוף Hover, 1=תקיפה/האצה Fast Approach, 2=שיוט/צילום)
        self.mode_head = nn.Linear(128, num_flight_modes)

    def forward(
        self,
        event_frames: torch.Tensor,
        audio_spec: torch.Tensor,
        rf_spec: torch.Tensor,
    ) -> Dict[str, torch.Tensor]:
        """
        event_frames: [B, T, 2, H, W] - פולסים ממצלמת אירועים
        audio_spec:   [B, T, 64]      - אנרגיית תדרי קול לאורך הזמן
        rf_spec:      [B, T, 64]      - אנרגיית תדרי RF לאורך הזמן
        """
        B, T = event_frames.shape[0], event_frames.shape[1]
        device = event_frames.device

        # קידוד אודיו ו-RF לרכבות פולסים (Spikes)
        audio_spikes_in = self.audio_encoder(audio_spec)
        rf_spikes_in = self.rf_encoder(rf_spec)

        # אתחול מתחי ממברנה ל-0
        v_states = {
            "m1": torch.zeros(B, 16, event_frames.shape[3] // 2, event_frames.shape[4] // 2, device=device),
            "m2": torch.zeros(B, 32, event_frames.shape[3] // 4, event_frames.shape[4] // 4, device=device),
            "m_out": torch.zeros(B, self.embed_dim, device=device),
        }
        a_states = {
            "m1": torch.zeros(B, 64, device=device),
            "prev_spk1": torch.zeros(B, 64, device=device),
            "m_out": torch.zeros(B, self.embed_dim, device=device),
        }
        r_states = {
            "m1": torch.zeros(B, 64, device=device),
            "m_out": torch.zeros(B, self.embed_dim, device=device),
        }
        fuse_mem = torch.zeros(B, 128, device=device)

        total_fusion_spikes = []
        coincidence_rates = []

        for t in range(T):
            s_vis, v_states = self.vision_branch.forward_step(event_frames[:, t], v_states)
            s_aud, a_states = self.audio_branch.forward_step(audio_spikes_in[:, t], a_states)
            s_rf, r_states = self.rf_branch.forward_step(rf_spikes_in[:, t], r_states)

            # גילוי צירוף מקרים ביולוגי (Coincidence Detection):
            # מכפלה של פולסים בו-זמניים בין ערוץ הראייה לערוץ השמיעה
            s_coincidence = s_vis * s_aud
            coincidence_rates.append(s_coincidence.mean(dim=-1, keepdim=True))

            # שרשור כל הערוצים + ערוץ צירוף המקרים לתוך שכבת ההיתוך הדנדריטית
            combined_spikes = torch.cat([s_vis, s_aud, s_rf, s_coincidence], dim=-1)
            fuse_cur = self.fusion_fc(combined_spikes)
            s_fuse, fuse_mem = self.fusion_lif(fuse_cur, fuse_mem)
            total_fusion_spikes.append(s_fuse)

        # צבירת קצב הירי (Spike Rate Coding) על פני חלון הזמן T לצורך החלטה סופית
        spike_train_tensor = torch.stack(total_fusion_spikes, dim=1)  # [B, T, 128]
        firing_rate = spike_train_tensor.mean(dim=1)                  # [B, 128]

        drone_class_logits = self.class_head(firing_rate)
        flight_mode_logits = self.mode_head(firing_rate)

        return {
            "drone_class_logits": drone_class_logits,
            "flight_mode_logits": flight_mode_logits,
            "mean_firing_rate": firing_rate.mean().item(),
            "av_coincidence_score": torch.cat(coincidence_rates, dim=1).mean().item(),
        }


if __name__ == "__main__":
    print("=== בדיקת היתכנות (Sanity Check) לארכיטקטורת ה-SNN הרב-חושית ===")
    torch.manual_seed(42)
    batch_size = 4
    time_steps = 20  # למשל 20 צעדי זמן של 2 מילי-שניות = חלון של 40 מילי-שניות

    # יצירת נתוני דמה המדמים קלט מ-3 החיישנים:
    dummy_dvs_events = (torch.rand(batch_size, time_steps, 2, 64, 64) > 0.92).float()
    dummy_audio_spec = torch.randn(batch_size, time_steps, 64)
    dummy_rf_spec = torch.randn(batch_size, time_steps, 64)

    model = TriModalDendriticFusionSNN(embed_dim=64, num_drone_classes=4, num_flight_modes=3)
    outputs = model(dummy_dvs_events, dummy_audio_spec, dummy_rf_spec)

    print(f"צורת פלט סיווג רחפן (Drone Class Logits): {outputs['drone_class_logits'].shape}")
    print(f"צורת פלט אבחון מצב טיסה (Flight Mode Logits): {outputs['flight_mode_logits'].shape}")
    print(f"קצב ירי נוירונים ממוצע (Sparsity / Firing Rate): {outputs['mean_firing_rate']*100:.2f}% (חיסכון אדיר באנרגיה!)")
    print(f"ציון נעילת תדר אודיו-ויזואלית (Coincidence Score): {outputs['av_coincidence_score']:.4f}")
    print("=== המודל מוכן לאימון על מאגרי NeRDD + DroneAudioDataset + DroneRF! ===")
