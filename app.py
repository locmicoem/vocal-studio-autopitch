import streamlit as st
import numpy as np, pandas as pd, librosa, soundfile as sf, io
from scipy.ndimage import median_filter

st.set_page_config(page_title="Vocal Studio AutoPitch",page_icon="🎙️",layout="wide")
st.markdown("""<style>
.stApp{background:#091017;color:#edf7f7}
section[data-testid="stSidebar"]{background:#101c25}
div[data-testid="stMetric"]{background:#10232b;padding:12px;border-radius:12px;border:1px solid #24424d}
</style>""",unsafe_allow_html=True)
st.title("🎙️ VOCAL STUDIO — AUTO PITCH")
st.caption("Tự dò nốt · tự chỉnh từng nốt trong câu · giữ thời lượng tổng")
st.info("Chỉ xử lý vocal bạn sở hữu hoặc được cấp phép. Chỉnh cao độ không thay đổi quyền bản quyền.")

SCALES={
"Major (trưởng)":[0,2,4,5,7,9,11],
"Natural Minor (thứ tự nhiên)":[0,2,3,5,7,8,10],
"Harmonic Minor (thứ hòa âm)":[0,2,3,5,7,8,11],
"Pentatonic Major":[0,2,4,7,9],
"Pentatonic Minor":[0,3,5,7,10],
"Chromatic (không khóa tông)":list(range(12))}
NOTES=["C","C#","D","D#","E","F","F#","G","G#","A","A#","B"]
def midi_name(m):
    m=int(round(float(m))); return f"{NOTES[m%12]}{m//12-1}"
def scale_targets(midi,root,scale):
    allowed={(root+x)%12 for x in SCALES[scale]}
    candidates=[m for m in range(int(round(midi))-12,int(round(midi))+13) if m%12 in allowed]
    return min(candidates,key=lambda x:abs(x-midi))
def read_audio(raw):
    y,sr=sf.read(io.BytesIO(raw),dtype="float32",always_2d=False)
    if y.ndim==2:y=np.mean(y,axis=1)
    target=22050
    if sr!=target:y=librosa.resample(y,orig_sr=sr,target_sr=target)
    return y.astype(np.float32),target
def analyze(y,sr,fmin,fmax,hop=256):
    f0,voiced,prob=librosa.pyin(y,fmin=fmin,fmax=fmax,sr=sr,frame_length=2048,hop_length=hop,fill_na=np.nan)
    times=librosa.times_like(f0,sr=sr,hop_length=hop)
    midi=librosa.hz_to_midi(f0)
    valid=np.isfinite(midi)&(prob>=0.45)
    q=np.full(len(midi),-999,dtype=int)
    q[valid]=np.rint(midi[valid]).astype(int)
    # Smooth only valid runs; don't bridge silence.
    for i in range(1,len(q)-1):
        if q[i-1]==q[i+1] and q[i]!=q[i-1] and q[i]!=-999:q[i]=q[i-1]
    rows=[];i=0
    while i<len(q):
        if q[i]==-999:i+=1;continue
        start=i;note=q[i];j=i+1
        while j<len(q) and q[j]==note:j+=1
        t0=max(0,times[start]-0.025)
        t1=min(len(y)/sr,times[j-1]+hop/sr)
        if t1-t0>=0.075:
            vv=midi[start:j];vv=vv[np.isfinite(vv)]
            measured=float(np.median(vv)) if len(vv) else float(note)
            conf=float(np.nanmedian(prob[start:j]))
            rows.append({"Câu/nốt":len(rows)+1,"Bắt đầu":round(t0,3),"Kết thúc":round(t1,3),
                         "Nốt dò":midi_name(note),"MIDI gốc":int(note),"MIDI đo":round(measured,2),
                         "Độ tin cậy":round(conf,2)})
        i=j
    return pd.DataFrame(rows),times,f0,prob
def pitch_segment(y,sr,start,end,steps):
    a=max(0,int(start*sr));b=min(len(y),int(end*sr))
    if b-a<int(.09*sr) or abs(steps)<0.03:return
    margin=int(.06*sr);x0=max(0,a-margin);x1=min(len(y),b+margin)
    segment=y[x0:x1]
    shifted=librosa.effects.pitch_shift(segment,sr=sr,n_steps=float(steps),bins_per_octave=12,res_type="soxr_hq")
    left=a-x0;shifted=shifted[left:left+(b-a)]
    n=min(len(shifted),b-a)
    fade=min(int(.02*sr),n//4)
    if fade>1:
        ramp=np.linspace(0,1,fade,dtype=np.float32)
        shifted[:fade]=y[a:a+fade]*(1-ramp)+shifted[:fade]*ramp
        shifted[-fade:]=shifted[-fade:]*(1-ramp)+y[b-fade:b]*ramp
    y[a:a+n]=shifted[:n]
def plot_wave(y,sr,df):
    import plotly.graph_objects as go
    step=max(1,len(y)//10000);t=np.arange(0,len(y),step)/sr
    fig=go.Figure(go.Scatter(x=t,y=y[::step],mode="lines",line=dict(color="#38ead2",width=1)))
    for _,r in df.iterrows():
        fig.add_vrect(x0=r["Bắt đầu"],x1=r["Kết thúc"],fillcolor="#a4ff5e",opacity=.12,line_width=0)
    fig.update_layout(height=230,margin=dict(l=8,r=8,t=10,b=20),paper_bgcolor="#0b151d",plot_bgcolor="#0b151d",
                      font_color="#eaf5f5",xaxis_title="Thời gian (giây)",yaxis=dict(visible=False),showlegend=False)
    return fig

with st.sidebar:
    st.header("Thiết lập giọng")
    voice=st.selectbox("Quãng giọng",["Nam trầm","Nam trung / cao","Nữ trung","Nữ cao","Tùy chỉnh"],index=1)
    ranges={"Nam trầm":(65,350),"Nam trung / cao":(80,500),"Nữ trung":(130,750),"Nữ cao":(180,1000)}
    if voice=="Tùy chỉnh":
        fmin=st.number_input("F0 thấp nhất",40,500,80);fmax=st.number_input("F0 cao nhất",100,1500,800)
    else:fmin,fmax=ranges[voice]
    st.caption("Quãng giọng đúng giúp hạn chế dò nhầm quãng tám.")

up=st.file_uploader("① Tải vocal khô (WAV khuyến nghị)",type=["wav","flac","ogg","mp3"])
if up:
    try:
        y,sr=read_audio(up.getvalue())
        st.success(f"Đã nạp {up.name} · {len(y)/sr:.1f} giây")
        with st.spinner("Đang nhận diện cao độ và phân đoạn nốt…"):
            df,times,f0,prob=analyze(y,sr,fmin,fmax)
        if df.empty:
            st.error("Không tìm thấy nốt ổn định. Hãy thử vocal khô, ít nhạc nền hoặc đổi quãng giọng.")
        else:
            st.subheader("② Chọn tông và mức tự chỉnh")
            c1,c2,c3=st.columns(3)
            with c1:rootnote=st.selectbox("Tông gốc",NOTES,index=0)
            with c2:scale=st.selectbox("Thang âm",list(SCALES.keys()),index=0)
            with c3:strength=st.slider("Mức tự chỉnh",0,100,75,help="0% giữ nguyên; 100% đưa nốt về nốt gần nhất trong thang âm.")
            c4,c5=st.columns(2)
            with c4: tolerance=st.slider("Chỉ sửa nốt lệch hơn (cent)",0,100,18)
            with c5: keep_low=st.slider("Bỏ qua nốt tin cậy thấp hơn",0.0,1.0,0.50,0.05)
            root_idx=NOTES.index(rootnote)
            targets=[]
            for _,r in df.iterrows():
                measured=float(r["MIDI đo"])
                target=scale_targets(measured,root_idx,scale)
                cents=(target-measured)*100
                if abs(cents)<tolerance or float(r["Độ tin cậy"])<keep_low: target_m=measured
                else: target_m=measured+(target-measured)*strength/100
                targets.append((target,target_m,cents))
            preview=df.copy()
            preview["Nốt đích"]=[midi_name(x[0]) for x in targets]
            preview["Chỉnh (cent)"]=[round((x[1]-float(r["MIDI đo"]))*100) for x,(_,r) in zip(targets,df.iterrows())]
            st.subheader("③ Xem trước từng nốt sẽ được chỉnh")
            st.plotly_chart(plot_wave(y,sr,df),use_container_width=True)
            st.dataframe(preview[["Câu/nốt","Bắt đầu","Kết thúc","Nốt dò","Nốt đích","Chỉnh (cent)","Độ tin cậy"]],use_container_width=True,hide_index=True)
            st.caption("Bảng cho biết thuật toán định chỉnh từng đoạn nốt. Bạn có thể đổi tông, thang âm hoặc mức chỉnh trước khi render.")
            st.subheader("④ Tự động chỉnh vocal")
            if st.button("✨ TỰ ĐỘNG CHỈNH CAO ĐỘ TỪNG NỐT / TỪNG CÂU",type="primary",use_container_width=True):
                out=y.copy()
                with st.spinner("Đang chỉnh pitch từng nốt, giữ nguyên độ dài tổng…"):
                    for (_,r),(_,target_m,_) in zip(df.iterrows(),targets):
                        steps=(target_m-float(r["MIDI đo"]))
                        pitch_segment(out,sr,float(r["Bắt đầu"]),float(r["Kết thúc"]),steps)
                buf=io.BytesIO();sf.write(buf,out,sr,format="WAV",subtype="PCM_24")
                st.session_state["auto_pitch"]=buf.getvalue()
                st.session_state["auto_pitch_name"]=up.name.rsplit(".",1)[0]+"_AutoPitch.wav"
                st.success("Đã hoàn thành tự chỉnh cao độ.")
            if "auto_pitch" in st.session_state:
                st.audio(st.session_state["auto_pitch"],format="audio/wav")
                st.download_button("⬇ Tải Vocal AutoPitch WAV 24-bit",st.session_state["auto_pitch"],
                    file_name=st.session_state["auto_pitch_name"],mime="audio/wav",use_container_width=True)
            st.divider()
            st.warning("Đây là AutoPitch tự động theo từng đoạn nốt, không phải Melodyne/Auto-Tune chuyên nghiệp. Dò nốt có thể nhầm khi giọng luyến, rung mạnh, phụ âm, bè chồng hoặc vocal có nhạc nền. Hãy nghe kiểm tra trước khi ghép beat.")
    except Exception as e:st.error(f"Lỗi đọc/xử lý file: {e}")
else:
    st.markdown("""
### Cách dùng
1. Nạp vocal khô.
2. Chọn quãng giọng, tông và thang âm.
3. Chọn mức tự chỉnh.
4. Xem bảng nốt dự kiến.
5. Bấm nút tự động chỉnh và tải WAV 24-bit.
""")
