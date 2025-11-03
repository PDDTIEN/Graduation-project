import pandas as pd
import numpy as np
from dataclasses import dataclass
from datetime import datetime
from typing import List, Dict, Optional, Tuple

# ==================================================
# CẤU HÌNH
# ==================================================

CHANNEL_COST = {
    "push": 0.01,
    "email": 0.03,
    "sms": 0.35,
    "phone": 0.90  # giả định chi phí tương đối
}

BASE_UPLIFT = {
    "push": 0.06,
    "email": 0.11,
    "sms": 0.20,
    "phone": 0.25  # giả định gọi điện hiệu quả cao nhưng đắt
}

SEGMENT_CHANNEL_MOD = {
    "LOST":   {"sms": +0.05, "email": +0.07, "push": +0.03, "phone": +0.04},
    "LIGHT":  {"email": +0.05, "push": +0.05},
    "NEW":    {"push": +0.06, "email": +0.04, "sms": -0.05},
    "ACTIVE": {"push": +0.05, "email": +0.03, "sms": -0.03},
    "LOYAL":  {"email": +0.05, "push": +0.04, "sms": -0.04, "phone": +0.02},
    "BIG SPENDER": {"email": +0.06, "push": +0.03, "sms": -0.06, "phone": +0.05},
    "STARS":  {"email": +0.07, "push": +0.04, "sms": -0.08, "phone": +0.06},
    "REGULARS": {"email": +0.04, "push": +0.04, "sms": -0.02},
    "OTHER":  {}
}

MIN_INTERVAL_DAYS = 3
GLOBAL_MIN_OBS = 2
DEFAULT_LOOKAHEAD_DAYS = 10

# Stage theo tỷ lệ recency / expected_cycle
STAGE_RULES = [
    (0.60, "SAFE", "Trong chu kỳ bình thường", "none"),
    (0.85, "ATTENTION", "Sắp tới ngưỡng mua lặp lại", "light_nudge"),
    (1.05, "DUE", "Đã chạm chu kỳ kỳ vọng", "primary"),
    (1.30, "LATE", "Trễ hơn chu kỳ", "incentive"),
    (9.99, "AT_RISK", "Quá hạn dài", "escalation")
]

# Mapping action → kênh đề xuất sơ cấp (trước cooldown / phone logic)
ACTION_CHANNEL_CANDIDATES = {
    "none": [],
    "light_nudge": ["push"],
    "primary": ["email", "push"],
    "incentive": ["email", "push"],
    "escalation": ["sms", "email"]
}

# Cooldown chống spam (ngày)
COOLDOWN_DAYS = {
    "push": 1,
    "email": 3,
    "sms": 14,
    "phone": 21  # tránh gọi liên tục
}

# ==================================================
# DATA CLASS
# ==================================================

@dataclass
class TriggerRecommendation:
    customer_id: int
    segment: str
    recency_days: int
    expected_cycle: float
    cycle_ratio: float
    stage: str
    action_level: str
    natural_purchase_prob_next_N_days: float
    chosen_channels: List[str]
    channel_scores: Dict[str, float]
    suppressed_channels: Dict[str, str]
    scheduled_day_offset: int
    rationale: List[str]
    suggested_message_type: str
    offer_intensity: str
    # Thêm 2 dòng tóm tắt
    line_action: Optional[str] = None
    line_timing: Optional[str] = None

# ==================================================
# INTERVAL / CYCLE
# ==================================================

def compute_customer_intervals(orders: pd.DataFrame,
                               date_col: str = "date",
                               customer_col: str = "customer_id") -> pd.DataFrame:
    df = orders.copy()
    df[date_col] = pd.to_datetime(df[date_col], errors="coerce")
    df = df.dropna(subset=[date_col])
    df = df.sort_values([customer_col, date_col])
    df["prev_date"] = df.groupby(customer_col)[date_col].shift(1)
    df["interval"] = (df[date_col] - df["prev_date"]).dt.days

    agg = (
        df.groupby(customer_col)
          .agg(
              last_order_date=(date_col, "max"),
              order_count=(date_col, "count"),
              interval_median=("interval", "median"),
              interval_mean=("interval", "mean"),
              interval_std=("interval", "std"),
              interval_count=("interval", "count")
          )
    )
    agg["expected_cycle_raw"] = agg["interval_median"].fillna(agg["interval_mean"])
    return agg.reset_index().rename(columns={customer_col: "customer_id"})

def global_cycle_fallback(interval_stats: pd.DataFrame) -> float:
    val = interval_stats["expected_cycle_raw"].dropna()
    if val.empty:
        return 14.0
    return max(MIN_INTERVAL_DAYS, float(val.median()))

def enrich_with_expected_cycle(interval_stats: pd.DataFrame,
                               segment_map: Dict[int, str],
                               per_segment_adjust: bool = True) -> pd.DataFrame:
    df = interval_stats.copy()
    df["segment"] = df["customer_id"].map(segment_map).fillna("OTHER")
    global_fallback = global_cycle_fallback(df)
    seg_ref = df.groupby("segment")["expected_cycle_raw"].median().to_dict()

    adj = []
    for _, r in df.iterrows():
        base = r["expected_cycle_raw"]
        if np.isnan(base) or r["interval_count"] < GLOBAL_MIN_OBS:
            seg_m = seg_ref.get(r["segment"])
            if seg_m is None or np.isnan(seg_m):
                base = global_fallback
            else:
                base = seg_m
        if per_segment_adjust:
            if r["segment"] in ("NEW", "ACTIVE"):
                base *= 0.9
            elif r["segment"] in ("LOST",):
                base *= 1.15
        base = max(MIN_INTERVAL_DAYS, base)
        adj.append(base)
    df["expected_cycle"] = adj
    return df

# ==================================================
# XÁC SUẤT MUA TỰ NHIÊN
# ==================================================

def estimate_natural_purchase_probability(recency_days: float,
                                          expected_cycle: float,
                                          lookahead_days: int = DEFAULT_LOOKAHEAD_DAYS) -> float:
    if expected_cycle <= 0:
        return 0.5
    lam = 1.0 / expected_cycle
    prob = 1 - np.exp(-lam * lookahead_days)
    ratio = recency_days / expected_cycle if expected_cycle > 0 else 0
    if ratio > 2:
        prob *= 0.7
    return float(np.clip(prob, 0, 1))

# ==================================================
# STAGE
# ==================================================

def determine_stage(ratio: float) -> Tuple[str, str]:
    for threshold, stage, _, action in STAGE_RULES:
        if ratio <= threshold:
            return stage, action
    return "UNKNOWN", "none"

# ==================================================
# SCORING CHANNELS
# ==================================================

def score_channels(candidates: List[str],
                   segment: str,
                   channel_perf: Optional[Dict[str, Dict[str, float]]] = None) -> Tuple[List[str], Dict[str, float]]:
    scores = {}
    for ch in candidates:
        perf = channel_perf.get(ch, {}) if channel_perf else {}
        base_conv = perf.get("conv_rate", 0.02)
        uplift = BASE_UPLIFT.get(ch, 0.05)
        seg_mod = SEGMENT_CHANNEL_MOD.get(segment, {}).get(ch, 0.0)
        cost_pen = CHANNEL_COST.get(ch, 0) * 0.5
        score = base_conv + uplift + seg_mod - cost_pen
        scores[ch] = score
    ranked = sorted(scores, key=lambda x: scores[x], reverse=True)
    return ranked, scores

# ==================================================
# COOLDOWN
# ==================================================

def build_last_send_lookup(last_send_log: Optional[pd.DataFrame]) -> Dict[Tuple[int, str], int]:
    if last_send_log is None or last_send_log.empty:
        return {}
    df = last_send_log.copy()
    df["last_sent_dt"] = pd.to_datetime(df["last_sent_dt"], errors="coerce")
    today = pd.Timestamp.utcnow().normalize()
    df["days_since"] = (today - df["last_sent_dt"]).dt.days
    lookup = {
        (int(r.customer_id), str(r.channel)): int(r.days_since)
        for r in df.itertuples(index=False)
        if pd.notna(r.last_sent_dt)
    }
    return lookup

def apply_cooldowns(customer_id: int,
                    channels_ranked: List[str],
                    last_send_lookup: Dict[Tuple[int, str], int],
                    cooldown_days: Dict[str, int]) -> Tuple[List[str], Dict[str, str], List[str]]:
    if not channels_ranked:
        return channels_ranked, {}, []
    suppressed = {}
    rationale_extra = []
    for ch in list(channels_ranked):
        need = cooldown_days.get(ch)
        if need is None:
            continue
        days_since = last_send_lookup.get((customer_id, ch))
        if days_since is not None and days_since < need:
            suppressed[ch] = f"cooldown {days_since}<{need}d"
    if suppressed:
        remaining = [c for c in channels_ranked if c not in suppressed]
        rationale_extra.append("Cooldown: loại " + ", ".join([f"{k}({v})" for k, v in suppressed.items()]))
    else:
        remaining = channels_ranked
    return remaining, suppressed, rationale_extra

# ==================================================
# OFFER & MESSAGE
# ==================================================

def schedule_offset_days(stage: str, ratio: float, expected_cycle: float) -> int:
    if stage in ("DUE", "LATE", "AT_RISK"):
        return 0
    if stage == "ATTENTION":
        target_ratio = 0.75
        if ratio >= target_ratio:
            return 0
        remaining = (target_ratio - ratio) * expected_cycle
        return max(0, int(round(remaining)))
    return 0

def offer_intensity(stage: str, segment: str) -> str:
    if stage in ("SAFE", "ATTENTION"):
        return "none" if segment in ("STARS", "BIG SPENDER") else "low"
    if stage == "DUE":
        return "low"
    if stage == "LATE":
        return "medium"
    if stage == "AT_RISK":
        return "high"
    return "low"

def message_type(stage: str, segment: str) -> str:
    if stage == "ATTENTION":
        return "reminder_value_prop"
    if stage == "DUE":
        return "reminder_personalized"
    if stage == "LATE":
        return "incentive_offer"
    if stage == "AT_RISK":
        return "winback_urgency"
    return "neutral_update"

# ==================================================
# PHONE (GỌI ĐIỆN) LOGIC
# ==================================================

def should_add_phone_channel(stage: str,
                             segment: str,
                             customer_avg_order_value: Optional[float],
                             global_aov: Optional[float]) -> bool:
    high_value_segments = {"STARS", "BIG SPENDER", "LOYAL"}
    if stage == "AT_RISK":
        return True
    if stage == "LATE" and segment in high_value_segments:
        return True
    if customer_avg_order_value and global_aov:
        if customer_avg_order_value >= 2 * global_aov and stage in ("LATE", "AT_RISK"):
            return True
    return False

# ==================================================
# TWO LINE SUMMARY
# ==================================================

def two_line_summary(rec: TriggerRecommendation) -> Tuple[str, str]:
    intent_map = {
        "reminder_value_prop": "nhắc giá trị",
        "reminder_personalized": "nhắc cá nhân hoá",
        "incentive_offer": "ưu đãi kích cầu",
        "winback_urgency": "winback khẩn",
        "neutral_update": "cập nhật"
    }
    intent = intent_map.get(rec.suggested_message_type, "nhắc lại")
    if rec.offer_intensity in ("medium", "high") and "ưu đãi" not in intent:
        intent += " + ưu đãi"
    label_map = {
        "email": "email",
        "push": "push",
        "sms": "sms",
        "phone": "gọi điện"
    }
    if rec.chosen_channels:
        ch_label = ", ".join(label_map.get(c, c) for c in rec.chosen_channels)
        action_line = f"Làm gì: Gửi {ch_label} ({intent})"
    else:
        action_line = "Làm gì: Chưa cần gửi (xác suất tự mua tương đối cao)"
    when = rec.scheduled_day_offset
    timing_line = f"Sau bao lâu: {'0 ngày (gửi ngay)' if when == 0 else str(when) + ' ngày nữa'}"
    return action_line, timing_line

# ==================================================
# CORE RECOMMENDER (1 KHÁCH)
# ==================================================

def recommend_engagement_for_customer(customer_id: int,
                                      today: datetime,
                                      interval_df: pd.DataFrame,
                                      segment_map: Dict[int, str],
                                      channel_perf: Optional[Dict[str, Dict[str, float]]] = None,
                                      lookahead_days: int = DEFAULT_LOOKAHEAD_DAYS,
                                      last_send_lookup: Optional[Dict[Tuple[int, str], int]] = None,
                                      cooldown_days: Optional[Dict[str, int]] = None,
                                      customer_avg_order_value: Optional[float] = None,
                                      global_aov: Optional[float] = None) -> TriggerRecommendation:
    if cooldown_days is None:
        cooldown_days = COOLDOWN_DAYS
    if last_send_lookup is None:
        last_send_lookup = {}
    seg = segment_map.get(customer_id, "OTHER")
    row = interval_df.loc[interval_df["customer_id"] == customer_id]

    if row.empty:
        rec = TriggerRecommendation(
            customer_id=customer_id,
            segment=seg,
            recency_days=-1,
            expected_cycle=14,
            cycle_ratio=0,
            stage="NO_DATA",
            action_level="none",
            natural_purchase_prob_next_N_days=0.0,
            chosen_channels=[],
            channel_scores={},
            suppressed_channels={},
            scheduled_day_offset=0,
            rationale=["Không có dữ liệu đơn hàng."],
            suggested_message_type="neutral_update",
            offer_intensity="none"
        )
        rec.line_action, rec.line_timing = two_line_summary(rec)
        return rec

    r = row.iloc[0]
    last_date = r["last_order_date"]
    recency_days = (today.date() - last_date.date()).days if pd.notna(last_date) else -1
    expected_cycle = r["expected_cycle"]
    ratio = recency_days / expected_cycle if expected_cycle > 0 and recency_days >= 0 else 0

    stage, action_level = determine_stage(ratio)
    natural_prob = estimate_natural_purchase_probability(recency_days, expected_cycle, lookahead_days) if recency_days >= 0 else 0.0

    # Chọn kênh sơ bộ
    candidates = ACTION_CHANNEL_CANDIDATES.get(action_level, []).copy()

    # Thêm phone vào candidate nếu cần (để chấm điểm chung)
    if should_add_phone_channel(stage, seg, customer_avg_order_value, global_aov):
        if "phone" not in candidates:
            candidates.insert(0, "phone")

    ranked, ch_scores = score_channels(candidates, seg, channel_perf)

    rationale = [
        f"Recency={recency_days}d; expected_cycle≈{expected_cycle:.1f}d; ratio={ratio:.2f}",
        f"Stage={stage} → action_level={action_level}",
        f"Xác suất mua tự nhiên {lookahead_days}d tới ≈ {natural_prob*100:.1f}%"
    ]

    # Nếu không cần hành động & xác suất cao → không gửi
    if action_level == "none" and natural_prob > 0.55:
        rationale.append("Tự mua cao → hoãn kích hoạt.")
        ranked = []
        ch_scores = {}

    # Áp dụng cooldown
    ranked_after, suppressed, rationale_cd = apply_cooldowns(
        customer_id, ranked, last_send_lookup, cooldown_days
    )
    if rationale_cd:
        rationale.extend(rationale_cd)
    ranked = ranked_after

    offer_lvl = offer_intensity(stage, seg)
    msg_type = message_type(stage, seg)
    offset = schedule_offset_days(stage, ratio, expected_cycle)

    # Tinh chỉnh: nếu escalate & seg VIP, tránh sms tốn kém (ưu tiên phone/email/push)
    if offer_lvl in ("medium", "high") and seg in ("STARS", "BIG SPENDER", "LOYAL"):
        if "sms" in ranked and "phone" in ranked:
            # Giữ phone, loại sms nếu có email/push hỗ trợ
            ranked = [c for c in ranked if c != "sms"]
            rationale.append("Loại SMS (VIP) ưu tiên phone + email/push.")

    rec = TriggerRecommendation(
        customer_id=customer_id,
        segment=seg,
        recency_days=recency_days,
        expected_cycle=expected_cycle,
        cycle_ratio=ratio,
        stage=stage,
        action_level=action_level,
        natural_purchase_prob_next_N_days=natural_prob,
        chosen_channels=ranked,
        channel_scores=ch_scores,
        suppressed_channels=suppressed,
        scheduled_day_offset=offset,
        rationale=rationale,
        suggested_message_type=msg_type,
        offer_intensity=offer_lvl
    )
    rec.line_action, rec.line_timing = two_line_summary(rec)
    return rec

# ==================================================
# BATCH
# ==================================================

def batch_recommend(customer_ids: List[int],
                    orders: pd.DataFrame,
                    segment_series: pd.Series,
                    channel_perf: Optional[Dict[str, Dict[str, float]]] = None,
                    today: Optional[datetime] = None,
                    date_col: str = "date",
                    customer_col: str = "customer_id",
                    lookahead_days: int = DEFAULT_LOOKAHEAD_DAYS,
                    last_send_log: Optional[pd.DataFrame] = None,
                    cooldown_days: Optional[Dict[str, int]] = None,
                    customer_value_df: Optional[pd.DataFrame] = None,
                    customer_value_col: str = "avg_order_value",
                    global_aov: Optional[float] = None) -> pd.DataFrame:
    """
    customer_value_df (optional): DataFrame có customer_id + avg_order_value (hoặc value khác).
    global_aov: nếu không truyền sẽ tính median từ customer_value_df.
    """
    if today is None:
        today = datetime.utcnow()
    interval_raw = compute_customer_intervals(orders, date_col=date_col, customer_col=customer_col)
    segment_map = segment_series.to_dict()
    interval_enriched = enrich_with_expected_cycle(interval_raw, segment_map)
    last_send_lookup = build_last_send_lookup(last_send_log)

    value_map = {}
    if customer_value_df is not None and not customer_value_df.empty:
        tmp = customer_value_df.copy()
        if customer_value_col not in tmp.columns:
            raise ValueError(f"customer_value_col '{customer_value_col}' không tồn tại.")
        value_map = tmp.set_index("customer_id")[customer_value_col].to_dict()
        if global_aov is None:
            vals = [v for v in value_map.values() if v is not None]
            if vals:
                global_aov = float(np.median(vals))
    if global_aov is None:
        global_aov = 0.0

    recs = []
    for cid in customer_ids:
        rec = recommend_engagement_for_customer(
            customer_id=cid,
            today=today,
            interval_df=interval_enriched,
            segment_map=segment_map,
            channel_perf=channel_perf,
            lookahead_days=lookahead_days,
            last_send_lookup=last_send_lookup,
            cooldown_days=cooldown_days,
            customer_avg_order_value=value_map.get(cid),
            global_aov=global_aov
        )
        recs.append(rec)

    out = pd.DataFrame([{
        "customer_id": r.customer_id,
        "segment": r.segment,
        "recency_days": r.recency_days,
        "expected_cycle": r.expected_cycle,
        "cycle_ratio": round(r.cycle_ratio, 3),
        "stage": r.stage,
        "action_level": r.action_level,
        "natural_prob_next_days": r.natural_purchase_prob_next_N_days,
        "chosen_channels": ",".join(r.chosen_channels),
        "suppressed_channels": r.suppressed_channels,
        "scheduled_day_offset": r.scheduled_day_offset,
        "offer_intensity": r.offer_intensity,
        "message_type": r.suggested_message_type,
        "channel_scores": r.channel_scores,
        "line_action": r.line_action,
        "line_timing": r.line_timing,
        "rationale": " | ".join(r.rationale)
    } for r in recs])
    return out

# ==================================================
# TIỆN ÍCH TÍCH HỢP PAGE 04
# ==================================================

def prepare_interval_environment(orders: pd.DataFrame,
                                 rfm_df: pd.DataFrame,
                                 last_send_log: Optional[pd.DataFrame]) -> Dict[str, any]:
    """
    Chuẩn bị dữ liệu dùng chung (cache trong Streamlit).
    rfm_df cần cột: customer_id, RFM_Level
    """
    seg_map = rfm_df.set_index("customer_id")["RFM_Level"].to_dict()
    interval_raw = compute_customer_intervals(orders)
    interval_enriched = enrich_with_expected_cycle(interval_raw, seg_map)
    last_lookup = build_last_send_lookup(last_send_log)
    return {
        "segment_map": seg_map,
        "interval_enriched": interval_enriched,
        "last_send_lookup": last_lookup
    }

def get_reactivation_recommendation_for_customer(customer_id: int,
                                                  env: Dict[str, any],
                                                  channel_perf: Optional[Dict[str, Dict[str, float]]] = None,
                                                  today: Optional[datetime] = None,
                                                  lookahead_days: int = 10,
                                                  cooldown_days: Optional[Dict[str, int]] = None,
                                                  customer_avg_order_value: Optional[float] = None,
                                                  global_aov: Optional[float] = None) -> TriggerRecommendation:
    if today is None:
        today = datetime.utcnow()
    rec = recommend_engagement_for_customer(
        customer_id=customer_id,
        today=today,
        interval_df=env["interval_enriched"],
        segment_map=env["segment_map"],
        channel_perf=channel_perf,
        lookahead_days=lookahead_days,
        last_send_lookup=env.get("last_send_lookup", {}),
        cooldown_days=cooldown_days,
        customer_avg_order_value=customer_avg_order_value,
        global_aov=global_aov
    )
    return rec

# ==================================================
# DEMO (có thể xóa trong production)
# ==================================================

if __name__ == "__main__":
    demo_orders = pd.DataFrame({
        "customer_id":[1001,1001,1001,1002,1002,1003,1004,1004],
        "order_id":[1,2,3,4,5,6,7,8],
        "date":[
            "2025-06-30","2025-07-15","2025-07-28",
            "2025-07-05","2025-08-01",
            "2025-07-20",
            "2025-06-01","2025-07-10"
        ],
        "gross_sales":[120,130,150,90,110,200,300,250]
    })
    demo_orders["date"] = pd.to_datetime(demo_orders["date"])

    rfm_demo = pd.DataFrame({
        "customer_id":[1001,1002,1003,1004,1005],
        "RFM_Level":["LOYAL","LIGHT","NEW","STARS","LOST"]
    })

    last_send_log = pd.DataFrame({
        "customer_id":[1001,1001,1002,1004],
        "channel":["email","push","sms","email"],
        "last_sent_dt":[
            "2025-08-16",
            "2025-08-17",
            "2025-08-08",
            "2025-08-08"
        ]
    })

    channel_perf_demo = {
        "email":{"conv_rate":0.045},
        "push":{"conv_rate":0.028},
        "sms":{"conv_rate":0.07},
        "phone":{"conv_rate":0.10}
    }

    value_df = pd.DataFrame({
        "customer_id":[1001,1002,1003,1004,1005],
        "avg_order_value":[500000,200000,150000,1200000,180000]
    })
    global_aov = float(value_df["avg_order_value"].median())

    env = prepare_interval_environment(demo_orders, rfm_demo, last_send_log)
    today_dt = datetime(2025,8,18)

    for cid in [1001,1002,1003,1004,1005]:
        rec = get_reactivation_recommendation_for_customer(
            customer_id=cid,
            env=env,
            channel_perf=channel_perf_demo,
            today=today_dt,
            customer_avg_order_value=value_df.set_index("customer_id").loc[cid,"avg_order_value"] if cid in value_df.customer_id.values else None,
            global_aov=global_aov
        )
        print("="*60)
        print(f"Customer {cid}")
          # 2 dòng chính
        print(rec.line_action)
        print(rec.line_timing)
        # Chi tiết thêm
        print("Channels:", rec.chosen_channels)
        print("Suppressed:", rec.suppressed_channels)
        print("Stage:", rec.stage, "| Offer:", rec.offer_intensity, "| Msg:", rec.suggested_message_type)
        print("Rationale:", " | ".join(rec.rationale))