import io
import numpy as np
import streamlit as st
import librosa
import soundfile as sf
from scipy.signal import butter, sosfiltfilt

st.set_page_config(page_title="Vocal Studio Remix", page_icon="🎚️", layout="wide")

st.markdown("""
<style>
.block-container {padding-top: 1.5rem; max-width: 1250px;}
.main {background: #0b1020;}
h1,h2,h3 {letter-spacing: -.02em;}
[data-testid="stMetric"] {background: #151d32; padding: 14px; border-radius: 12px;}
.stAudio {width: 100%;}
</style>
""", unsafe_allow_html=True)

st.title("🎚️ Vocal Studio Remix")
st.caption("Phòng thu mini trên trình duyệt · chỉnh vocal · phối beat · xuất WAV")

with st.sidebar:
    st.header("📁 Nạp âm thanh")
    vocal_file = st.file_uploader("Vocal (WAV / MP3 / FLAC)", type=["wav","mp3","flac","ogg"], key="vocal")
    beat_file = st.file_uploader("Beat / nhạc nền (không bắt buộc)", type=["wav","mp3","flac","ogg"], key="beat")
    sr_out = st.selectbox("Tần số xuất", [44100, 48000], index=0)
    st.divider()
    st.caption("Chỉ tải lên và sử dụng nội dung bạn sở hữu hoặc đã được cấp phép.")

def load_audio(file, target_sr=44100):
    y, sr = librosa.load(file, sr=target_sr, mono=False)
    if y.ndim == 1:
        y = np.vstack([y, y])
    elif y.shape[0] > 2:
        y = y[:2]
    return y.astype(np.float32), target_sr

def normalize_peak(y, peak=0.95):
    m = float(np.max(np.abs(y))) if y.size else 0
    return y if m < 1e-9 else y * (peak / m)

def apply_eq(y, sr, low_cut, high_cut, presence):
    out = y.copy()
    if low_cut > 20:
        sos = butter(2, low_cut, btype="highpass", fs=sr, output="sos")
        out = sosfiltfilt(sos, out, axis=-1)
    if high_cut < sr/2 - 100:
        sos = butter(2, high_cut, btype="lowpass", fs=sr, output="sos")
        out = sosfiltfilt(sos, out, axis=-1)
    # Presence shelf-like band boost
    if presence != 0:
        sos = butter(2, [2500, min(7000, sr/2-100)], btype="bandpass", fs=sr, output="sos")
        band = sosfiltfilt(sos, out, axis=-1)
        out = out + band * (presence / 100.0) * 1.2
    return out

def compressor(y, threshold_db=-18, ratio=3.0, makeup_db=0):
    eps = 1e-8
    env = np.maximum(np.abs(y[0]), np.abs(y[1]))
    env_db = 20*np.log10(env + eps)
    over = np.maximum(env_db - threshold_db, 0)
    gain_db = -over * (1 - 1/ratio) + makeup_db
    gain = 10**(gain_db/20)
    return y * gain[np.newaxis, :]

def simple_reverb(y, amount, delay_ms, sr):
    if amount <= 0:
        return y
    d = max(1, int(sr * delay_ms / 1000))
    wet = np.zeros_like(y)
    for k, decay in enumerate([0.55, 0.34, 0.22, 0.13], start=1):
        shift = d*k
        if shift < y.shape[1]:
            wet[:, shift:] += y[:, :-shift] * decay
    return y*(1-amount) + wet*amount

def simple_delay(y, amount, delay_ms, feedback, sr):
    if amount <= 0:
        return y
    d = max(1, int(sr*delay_ms/1000))
    out = y.copy()
    for k in range(1, 5):
        shift = d*k
        if shift < y.shape[1]:
            out[:, shift:] += y[:, :-shift] * (amount * (feedback ** (k-1)))
    return out

def fit_length(y, n):
    if y.shape[1] >= n:
        return y[:, :n]
    return np.pad(y, ((0,0),(0,n-y.shape[1])))

if vocal_file is None:
    st.info("👈 Tải vocal ở thanh bên trái để bắt đầu.")
    st.markdown("""
    ### Quy trình
    1. Tải vocal và beat.
    2. Chỉnh cao độ, EQ, compressor và hiệu ứng.
    3. Nghe thử vocal hoặc bản mix.
    4. Xuất WAV để tiếp tục hoàn thiện trong DAW.
    """)
    st.stop()

try:
    vocal, sr = load_audio(vocal_file)
except Exception as e:
    st.error(f"Không đọc được vocal: {e}")
    st.stop()

st.subheader("1. Vocal")
c1,c2,c3 = st.columns(3)
c1.metric("Thời lượng", f"{vocal.shape[1]/sr:.1f} giây")
c2.metric("Sample rate", f"{sr:,} Hz")
c3.metric("Kênh", "Stereo")

with st.expander("Nghe vocal gốc", expanded=False):
    st.audio(vocal_file)

st.subheader("2. Chỉnh sửa và hiệu ứng")
a,b,c = st.columns(3)
with a:
    pitch = st.slider("Pitch (semitone)", -6.0, 6.0, 0.0, 0.5)
    tempo = st.slider("Tốc độ (%)", 75, 125, 100, 1)
    vocal_gain = st.slider("Âm lượng vocal (dB)", -18.0, 6.0, 0.0, 0.5)
with b:
    low_cut = st.slider("Cắt trầm (Hz)", 20, 250, 80, 5)
    presence = st.slider("Độ rõ / presence", -50, 50, 10, 1)
    high_cut = st.slider("Cắt cao (Hz)", 6000, 20000, 18000, 250)
with c:
    threshold = st.slider("Compressor threshold (dB)", -36, -6, -18, 1)
    ratio = st.slider("Compressor ratio", 1.0, 8.0, 3.0, 0.5)
    reverb = st.slider("Reverb", 0.0, 0.6, 0.12, 0.01)
    delay = st.slider("Delay", 0.0, 0.6, 0.0, 0.01)

with st.expander("Thiết lập delay và cân bằng"):
    d1,d2,d3 = st.columns(3)
    delay_ms = d1.slider("Thời gian delay (ms)", 80, 700, 260, 10)
    feedback = d2.slider("Feedback", 0.1, 0.8, 0.35, 0.05)
    pan = d3.slider("Pan vocal", -1.0, 1.0, 0.0, 0.05)

if st.button("⚡ Xử lý vocal", type="primary", use_container_width=True):
    with st.spinner("Đang xử lý vocal..."):
        y = vocal.copy()
        if tempo != 100:
            rate = tempo/100.0
            stretched = [librosa.effects.time_stretch(ch, rate=rate) for ch in y]
            y = np.vstack(stretched)
        if pitch != 0:
            shifted = [librosa.effects.pitch_shift(ch, sr=sr, n_steps=pitch) for ch in y]
            y = np.vstack(shifted)
        y = apply_eq(y, sr, low_cut, high_cut, presence)
        y = compressor(y, threshold, ratio, 0)
        y = simple_reverb(y, reverb, 45, sr)
        y = simple_delay(y, delay, delay_ms, feedback, sr)
        y *= 10**(vocal_gain/20)
        # constant-power pan
        angle = (pan + 1) * np.pi/4
        y[0] *= np.cos(angle)*np.sqrt(2)
        y[1] *= np.sin(angle)*np.sqrt(2)
        st.session_state["processed_vocal"] = normalize_peak(y)
        st.success("Đã xử lý vocal. Nghe thử bên dưới.")

processed = st.session_state.get("processed_vocal")
if processed is not None:
    buf = io.BytesIO()
    sf.write(buf, processed.T, sr_out, format="WAV", subtype="PCM_24")
    st.audio(buf.getvalue(), format="audio/wav")
    st.download_button("⬇️ Tải vocal đã xử lý (WAV 24-bit)", buf.getvalue(),
                       file_name="vocal_processed_24bit.wav", mime="audio/wav",
                       use_container_width=True)

st.subheader("3. Mix với beat")
if beat_file is None:
    st.caption("Chưa có beat. Tải beat ở thanh bên trái để mở phần mix.")
else:
    try:
        beat, _ = load_audio(beat_file)
        m1,m2,m3 = st.columns(3)
        beat_gain = m1.slider("Âm lượng beat (dB)", -24.0, 6.0, -6.0, 0.5)
        vocal_mix_gain = m2.slider("Âm lượng vocal trong mix (dB)", -18.0, 6.0, -2.0, 0.5)
        align = m3.selectbox("Căn thời lượng", ["Theo beat", "Theo vocal"])
        if st.button("🎛️ Tạo bản mix", use_container_width=True):
            v = processed if processed is not None else vocal
            n = max(v.shape[1], beat.shape[1]) if align == "Theo vocal" else beat.shape[1]
            v = fit_length(v, n)
            bt = fit_length(beat, n)
            mix = v*10**(vocal_mix_gain/20) + bt*10**(beat_gain/20)
            mix = normalize_peak(mix, 0.95)
            st.session_state["mix"] = mix
            st.success("Đã tạo bản mix.")
        mix = st.session_state.get("mix")
        if mix is not None:
            out = io.BytesIO()
            sf.write(out, mix.T, sr_out, format="WAV", subtype="PCM_24")
            st.audio(out.getvalue(), format="audio/wav")
            st.download_button("⬇️ Tải bản mix WAV 24-bit", out.getvalue(),
                               file_name="remix_mix_24bit.wav", mime="audio/wav",
                               use_container_width=True)
    except Exception as e:
        st.error(f"Không đọc được beat: {e}")

st.divider()
st.caption("Lưu ý: Pitch và tempo là công cụ sáng tạo âm thanh, không thay đổi quyền sở hữu hay giấy phép của bản thu. App không kiểm tra hoặc né hệ thống bản quyền.")
