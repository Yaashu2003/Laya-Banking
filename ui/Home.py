"""Decision Desk — Jev operations dashboard."""
from __future__ import annotations

import json
import math
import os
import pathlib
import sys
from datetime import date, timedelta

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import requests
import streamlit as st
import streamlit.components.v1 as components

ROOT = pathlib.Path(__file__).resolve().parents[1]
ASSETS = ROOT / "assets"
DATA = ROOT / "data" / "historical_payments.csv"
MODELS = ROOT / "models"
REGISTRY = MODELS / "registry.json"
sys.path.insert(0, str(ROOT))

st.set_page_config(page_title="Jev · Decision Desk", page_icon="◆", layout="wide")
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&display=swap');
.stApp,.stApp p,.stApp label,.stApp h1,.stApp h2,.stApp h3{font-family:'DM Sans',system-ui,sans-serif}
:root{--text-color:#18181b;--background-color:#f4f4f5;--secondary-background-color:#fff;--primary-color:#18181b;color-scheme:light}
html,body,[data-testid="stAppViewContainer"],[data-testid="stMain"]{background:#f4f4f5!important;color:#18181b!important}
.stApp{color:#18181b}
[data-testid="stMain"],[data-testid="stMain"] p,[data-testid="stMain"] label,[data-testid="stMain"] span,[data-testid="stMain"] h1,[data-testid="stMain"] h2,[data-testid="stMain"] h3,[data-testid="stMain"] [data-testid="stMarkdownContainer"] p,[data-testid="stMain"] [data-testid="stCaptionContainer"] p{color:#18181b!important}
.stTabs [data-baseweb="tab"]{color:#3f3f46!important}
.block-container{padding-top:1.6rem;max-width:1420px}
section[data-testid="stSidebar"]{background:#111318;border-right:1px solid #292c33} section[data-testid="stSidebar"] *{color:#f2f3f5!important}
section[data-testid="stSidebar"] button{color:#fff!important;background:#292d36!important}
section[data-testid="stSidebar"] [data-testid="stRadio"] label{padding:7px 9px;border-radius:8px}
section[data-testid="stSidebar"] [data-testid="stRadio"] label:hover{background:#242831}
section[data-testid="stSidebar"] [data-testid="stExpander"]{background:#191c23;border:1px solid #343943;border-radius:10px;overflow:hidden}
section[data-testid="stSidebar"] [data-testid="stExpander"] details>summary{background:#191c23!important;color:#f2f3f5!important}
section[data-testid="stSidebar"] [data-testid="stExpander"] details>summary p,section[data-testid="stSidebar"] [data-testid="stExpander"] details>summary span{color:#f2f3f5!important}
[data-testid="stMetric"]{background:#fff!important;border:1px solid #e0e3e8;border-radius:12px;padding:13px 16px;box-shadow:0 1px 2px #10182808}
[data-testid="stMetricLabel"], [data-testid="stMetricLabel"] p{color:#52525b!important}
[data-testid="stMetricValue"], [data-testid="stMetricValue"] div{color:#18181b!important;font-weight:650;letter-spacing:-.03em}
.eyebrow{font-size:.72rem;letter-spacing:.1em;text-transform:uppercase;font-weight:700;color:#667085}
.plain{background:#fff;border:1px solid #e0e3e8;border-radius:12px;padding:15px 17px;margin:.5rem 0 1rem;line-height:1.65}
.dark-callout{background:#20242c;color:#fff;border-radius:12px;padding:16px 19px;font-weight:550;margin:10px 0}
.muted{color:#667085} h1{letter-spacing:-.035em!important} h2,h3{letter-spacing:-.02em!important}
.status-ok,.status-off{border-radius:8px;padding:8px 10px;font-size:.84rem;font-weight:600;margin:.4rem 0}
.status-ok{background:#193627;color:#d4f5df}.status-off{background:#292d36;color:#e5e7eb}
div[data-testid="stTabs"] button{font-weight:550}
div.stButton>button[kind="primary"]{background:#344054;border-color:#344054;color:#fff}
div.stButton>button{border-radius:8px;min-height:2.45rem}
[data-testid="stDownloadButton"] button{background:#fff!important;color:#18181b!important;border:1px solid #c8cdd5!important;opacity:1!important}
[data-testid="stDataFrame"],[data-testid="stPlotlyChart"]{border-radius:12px;overflow:hidden}
</style>""", unsafe_allow_html=True)

API_BASE = os.getenv("DS_API", "http://127.0.0.1:8000").rstrip("/")

@st.cache_data(ttl=8, show_spinner=False)
def check_api():
    try:
        response = requests.get(f"{API_BASE}/health", timeout=1.5)
        response.raise_for_status()
        return response.json()
    except requests.RequestException:
        return None

def api_post(path, body):
    response = requests.post(f"{API_BASE}{path}", json=body, timeout=25)
    response.raise_for_status()
    return response.json()

def light_table(*args, **kwargs):
    return st.dataframe(*args, **kwargs)

@st.cache_data
def load_data():
    d = pd.read_csv(DATA, parse_dates=["date", "label_date"])
    d["reviewer_action"] = d["reviewer_action"].fillna("")
    return d

def registry_read():
    MODELS.mkdir(parents=True, exist_ok=True)
    if not REGISTRY.exists():
        payload = {"live_version":"v7", "previous_live":"v6", "versions":[
            {"version":"v7","date":"2026-11-29","status":"Live","training_start":"2026-10-16","training_end":"2026-11-22","fraud_found":73,"live_found":72,"genuine_held":4.8,"recommendation":"Go live"},
            {"version":"v6","date":"2026-11-28","status":"Retired","training_start":"2026-10-15","training_end":"2026-11-21","fraud_found":72,"live_found":75,"genuine_held":5.1,"recommendation":"Keep current"},
            {"version":"v5","date":"2026-11-27","status":"Retired","training_start":"2026-10-14","training_end":"2026-11-20","fraud_found":75,"live_found":75,"genuine_held":5.3,"recommendation":"Keep current"}]}
        REGISTRY.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return json.loads(REGISTRY.read_text(encoding="utf-8"))

def registry_write(r):
    REGISTRY.write_text(json.dumps(r, indent=2), encoding="utf-8")

def style_chart(fig, height=300):
    fig.update_layout(template="plotly_white",height=height, margin=dict(l=8,r=12,t=32,b=12), paper_bgcolor="rgba(0,0,0,0)",plot_bgcolor="rgba(0,0,0,0)",font=dict(color="#3f3f46",size=11),legend=dict(orientation="h",y=1.14,font=dict(color="#3f3f46")),title_font=dict(color="#18181b"),xaxis=dict(showgrid=False,tickfont=dict(color="#52525b"),title_font=dict(color="#3f3f46")),yaxis=dict(gridcolor="#e4e4e7",zeroline=False,tickfont=dict(color="#52525b"),title_font=dict(color="#3f3f46")))
    return fig

df = load_data()
api_status = check_api()
with st.sidebar:
    st.markdown("## ◆ Jev")
    st.caption("Decision Desk")
    st.caption("Payments · 60-day history")
    if api_status:
        st.markdown('<div class="status-ok">Decision service connected</div>',unsafe_allow_html=True)
        st.caption("Ticket routing is available")
    else:
        st.markdown('<div class="status-off">Ticket service is offline</div>',unsafe_allow_html=True)
    if "flow_running" not in st.session_state: st.session_state["flow_running"]=False
    section=st.radio("Workspace",["Ticket desk","Blocked","Pipeline","Simulator","Reports and learning","Audit log"],label_visibility="collapsed",key="main_section")
    page={"Ticket desk":"Ticket Routing","Blocked":"Blocked","Pipeline":"Pipeline","Simulator":"Transaction Lab","Reports and learning":"Daily Learning","Audit log":"Audit Log"}[section]
    with st.expander("Automation rules"):
        st.caption("Payment decision settings")
        st.slider("Approve below risk",0.0,1.0,.30,.01,key="approve_line")
        st.slider("Review unusual payments above",0.0,1.0,.50,.01,key="flag_line")
        st.slider("Block above risk",0.0,1.0,.80,.01,key="block_line")
    with st.expander("Service details"):
        st.caption(f"API: {API_BASE}")
        st.caption(f"Payment sample: {len(df):,} rows · local CSV")
        if api_status:
            st.caption("Jev service is connected")

today = df.date.max().normalize()
latest = df[df.date.eq(today)]
prior = df[df.date.eq(today - pd.Timedelta(days=1))]
max_settled = today - pd.Timedelta(days=7)
settled = df[(df.date <= max_settled) & (df.label_date <= today) & df.final_label.notna()].copy()

def intro(title, subtitle):
    st.title(title)
    st.caption(subtitle)
    live_kpis()

@st.fragment(run_every="1s")
def live_kpis():
    events=st.session_state.setdefault("flow_events",[])
    if st.session_state.get("flow_running"):
        rng=np.random.default_rng()
        for _ in range(st.session_state.get("flow_rate",10)):
            risk=float(rng.beta(1.4,5)); fraud=bool(rng.random()<.013)
            if fraud:risk=float(rng.uniform(.55,.99))
            kind=st.session_state.get("flow_dataset","Transactions")
            is_ticket=kind=="Tickets" or (kind=="Mixed" and rng.random()<.25)
            action="Review" if is_ticket and risk>.35 else "Block" if risk>=.8 else "Review" if risk>=.5 else "Approve"
            n=st.session_state.get("flow_count",0)+1;st.session_state["flow_count"]=n
            item={"Transaction":"TX-%06d"%n,"Type":"Ticket" if is_ticket else "Payment","Amount (₹)":int(rng.lognormal(7,1)),"Risk":round(risk,3),"Decision":action,"Fraud label":fraud,"Reviewer status":"Waiting" if action=="Review" else "Auto"}
            events.append(item)
            if is_ticket and action=="Review":
                st.session_state.setdefault("flow_tickets",[]).append({"ticket_id":f"TK-{n:06d}","customer_id":f"C-{(n%500)+1:04d}","text":f"Customer asks for help with a payment of ₹{item['Amount (₹)']:,} that was held for review.","source_payment":item["Transaction"],"status":"Needs review"})
            if not is_ticket and action=="Block":
                st.session_state.setdefault("flow_blocks",[]).append({"id":item["Transaction"],"customer":f"C-{(n%500)+1:04d}","amount":item["Amount (₹)"],"at":pd.Timestamp.now().timestamp(),"reason":"Looks unusual for this account","status":"Blocked"})
        del events[:-1500]
    total=len(events);pending=sum(e["Reviewer status"]=="Waiting" for e in events);blocked=sum(e["Decision"]=="Block" for e in events);automated=sum(e["Decision"] in ("Approve","Block") for e in events)
    if not total:
        total=len(latest);pending=int(latest.jev_action.eq("review").sum());blocked=int(latest.jev_action.eq("block").sum());automated=int(latest.jev_action.isin(["approve","block"]).sum())
    cols=st.columns(4)
    cols[0].metric("Transactions",f"{total:,}")
    cols[1].metric("Handled automatically",f"{(automated/max(1,total)):.0%}")
    cols[2].metric("Waiting for a person",f"{pending:,}")
    cols[3].metric("Blocked",f"{blocked:,}")
    if st.session_state.get("flow_running"):
        st.caption(f"Flow running · {st.session_state.get('flow_rate',10)} payments per second")
    if events:
        with st.expander("Latest transactions",expanded=False):
            light_table(pd.DataFrame(events[-8:][::-1]),hide_index=True,use_container_width=True)

def daily_learning():
    intro("Daily learning", "Jev improves from settled outcomes and your team's decisions. Nothing goes live without approval.")
    tabs=st.tabs(["Yesterday vs today","Versions","Team feedback","Data"])
    with tabs[0]:
        r=registry_read(); st.markdown(f'<div class="plain"><b>Running version {r["live_version"]}</b> · trained on settled payments · numbers refresh every morning</div>',unsafe_allow_html=True)
        def summary(x):
            n=len(x); held=x.jev_action.isin(["review","investigate"]).sum(); approved=(x.reviewer_action=="approve").sum()
            return n,int(held), (100*approved/held if held else 0), x.loc[x.jev_action.isin(["review","investigate"]),"amount"].sum()
        n,h,pct,val=summary(latest); pn,ph,ppct,pval=summary(prior)
        cols=st.columns(4)
        for c,label,value,delta in zip(cols,["Payments","Held for a person","Held, then approved by people","Value held (₹)"],[f"{n:,}",f"{h:,}",f"{pct:.0f}%",f"₹{val/100000:.1f} lakh"],[f"{n-pn:+,} vs yesterday",f"{h-ph:+,} vs yesterday",f"{pct-ppct:+.0f} pts vs yesterday",f"₹{(val-pval)/100000:+.1f} lakh"]): c.metric(label,value,delta)
        st.markdown(f'<div class="plain"><b>In plain words:</b> your team looked at {h:,} payments today. People approved {pct:.0f}% of the ones Jev held. Fraud takes days to confirm, so the most recent days can look better than they are.</div>',unsafe_allow_html=True)
        dates=sorted(df.date.unique())[-14:]; rows=[]
        for day in dates:
            x=df[df.date.eq(day)]; held=x.jev_action.isin(["review","investigate"]).sum(); approved=(x.reviewer_action=="approve").sum()
            rows.append((pd.Timestamp(day),held,100*approved/held if held else 0))
        hist=pd.DataFrame(rows,columns=["Day","Held for a person","Approved by people"])
        fig=go.Figure();fig.add_bar(x=hist.Day,y=hist["Held for a person"],name="Held for a person",marker_color="#d4d4d8");fig.add_scatter(x=hist.Day,y=hist["Approved by people"],name="Approved by people",mode="lines+markers",line=dict(color="#18181b",width=3),yaxis="y2")
        fig.update_layout(title="Last 14 days: payments held and how many people approved anyway",yaxis=dict(title="Payments",gridcolor="#e4e4e7"),yaxis2=dict(title="Share",overlaying="y",side="right",range=[0,100],ticksuffix="%",showgrid=False))
        st.plotly_chart(style_chart(fig,360),use_container_width=True)
        st.download_button("Download daily summary CSV",hist.to_csv(index=False),"daily-learning-summary.csv","text/csv")
    with tabs[1]:
        st.write("Each night a candidate is trained on settled records and compared beside the live version on the same payments and review budget.")
        r=registry_read(); versions=r["versions"]; live=next((v for v in versions if v["version"]==r["live_version"]),versions[0])
        a,b,c=st.columns(3);a.metric("Live version",r["live_version"]);b.metric("Fraud found",f"{live['fraud_found']}%");c.metric("Genuine payments held",f"{live['genuine_held']}%")
        if st.button("Train tonight's version now",type="primary"):
            try:
                from sklearn.linear_model import LogisticRegression
                feats=["jev_score","new_payee","location_change","new_device","account_age_days","payments_last_hour"]
                train=settled.dropna(subset=feats+["final_label"])
                if train.final_label.nunique()<2: st.warning("There are not enough settled fraud and genuine labels to train a candidate yet.")
                else:
                    model=LogisticRegression(max_iter=300,class_weight="balanced").fit(train[feats],train.final_label.astype(int))
                    evalx=train.tail(min(5000,len(train))); risks=model.predict_proba(evalx[feats])[:,1]; live_scores=evalx.jev_score.to_numpy()
                    budget=max(1,int(len(evalx)*.10)); truth=evalx.final_label.to_numpy().astype(int)
                    def capture(scores):
                        idx=np.argsort(scores)[-budget:]; chosen=truth[idx]; return round(100*chosen.sum()/max(1,truth.sum())),round(100*(budget-chosen.sum())/budget,1)
                    found,genuine=capture(risks);live_found,_=capture(live_scores)
                    num=max([int(v["version"][1:]) for v in versions]+[0])+1;ver=f"v{num}"
                    start=train.date.min().date().isoformat();end=train.date.max().date().isoformat()
                    entry={"version":ver,"date":date.today().isoformat(),"status":"Candidate","training_start":start,"training_end":end,"fraud_found":found,"live_found":live_found,"genuine_held":genuine,"recommendation":"Go live" if found>live_found else "Keep current"}
                    versions.insert(0,entry);r["versions"]=versions;r["candidate"] = ver;registry_write(r)
                    (MODELS/f"{ver}.json").write_text(json.dumps({"features":feats,"coefficients":model.coef_[0].tolist(),"intercept":float(model.intercept_[0]),"window":[start,end]},indent=2),encoding="utf-8")
                    st.success(f"Candidate {ver} trained on settled records through {end}. It found {found}% of fraud at a 10% review budget (live: {live_found}%).")
            except Exception as e: st.error(f"Could not train a candidate from the current data: {e}")
        candidates=[v["version"] for v in versions if v["version"]!=r["live_version"]]
        if candidates:
            choice=st.selectbox("Candidate or saved version",candidates)
            x,y=st.columns(2)
            if x.button("Approve and go live",use_container_width=True):
                old=r["live_version"];r["previous_live"]=old;r["live_version"]=choice
                for v in versions: v["status"]="Live" if v["version"]==choice else ("Retired" if v["version"]==old else v["status"])
                registry_write(r);st.success(f"{choice} is now live. Previous live version {old} is saved for rollback.")
            if y.button("Roll back to previous",use_container_width=True):
                target=r.get("previous_live")
                if target:
                    old=r["live_version"];r["live_version"]=target;r["previous_live"]=old
                    for v in versions: v["status"]="Live" if v["version"]==target else ("Retired" if v["version"]==old else v["status"])
                    registry_write(r);st.success(f"Rolled back to {target}.")
        light_table(pd.DataFrame([{ "Version":v["version"],"Date":v["date"],"Status":v["status"],"Trained on":f"{v['training_start']} to {v['training_end']}","Fraud found":f"{v['fraud_found']}%","Live found":f"{v['live_found']}%","Genuine held":f"{v['genuine_held']}%","Jev says":v["recommendation"]} for v in versions]),hide_index=True,use_container_width=True)
        st.caption("Fraud found compares both versions when the team can review the same number of payments. Each saved version can be restored.")
        with st.expander("Version history and training details"):
            for v in versions: st.write(f"{v['version']} · {v['status']} · window {v['training_start']} to {v['training_end']}")
    with tabs[1]:
        reviewed=df[df.reviewer_action.ne("")].copy();held=reviewed[reviewed.jev_action.isin(["review","investigate","block"])]
        approved=held[held.reviewer_action.eq("approve")]
        st.metric("Held payments approved by reviewers",f"{len(approved):,}",help="Reviewer decisions are used as feedback labels; confirmed fraud labels arrive later.")
        if len(approved):
            by=approved.groupby("jev_action").size().sort_values(ascending=False).rename("Approved by people").reset_index()
            light_table(by,hide_index=True,use_container_width=True)
            st.markdown('<div class="plain"><b>Suggestion:</b> review cases where a person approved a payment Jev held. Those examples can help tune the next version after their fraud labels settle.</div>',unsafe_allow_html=True)
        else: st.info("No reviewer labels are in this sample yet.")
        light_table(reviewed[["payment_id","date","amount","jev_action","reviewer_action","final_label"]].tail(30),hide_index=True,use_container_width=True)
    with tabs[3]:
        st.write("This sample contains 60 days of synthetic payment history with fraud labels that arrive later.")
        schema=pd.DataFrame({"Field":df.columns,"Meaning":["Unique payment reference","Payment day","Hour of day","Amount in rupees","Payment channel","Payee is new","Location changed","Device is new","Customer account age","Payments in the previous hour","Jev risk score","Jev routing action","Reviewer decision","Settled fraud label","Date the label settled"]})
        light_table(schema,hide_index=True,use_container_width=True)
        st.download_button("Download sample CSV",df.to_csv(index=False),"historical_payments_sample.csv","text/csv")
        upload=st.file_uploader("Upload payment CSV",type="csv")
        if upload:
            try:
                incoming=pd.read_csv(upload); missing=set(df.columns)-set(incoming.columns)
                if missing: st.error("Missing required columns: "+", ".join(sorted(missing)))
                else:
                    st.success(f"CSV is valid: {len(incoming):,} payment rows.")
                    light_table(incoming.head(8),hide_index=True,use_container_width=True)
                    if st.button("Use uploaded data for training"):
                        incoming.to_csv(DATA,index=False);load_data.clear();st.success("Uploaded data saved as the current training sample. Reload the page to use it.")
            except Exception as e: st.error(f"Could not read that CSV: {e}")
        if st.button("Switch back to sample data"):
            import shutil
            shutil.copy2(ROOT/"data"/"historical_payments_sample.csv",DATA)
            load_data.clear();st.success("The supplied sample data is restored. Reload the page to refresh the dashboard.")

def simulations():
    intro("Simulator", "Start a repeatable payment or ticket stream. Reviews and blocks appear in the other work tabs.")
    left,main=st.columns([1,2.5])
    with left:
        st.selectbox("Dataset",["Transactions","Tickets","Mixed"],key="flow_dataset")
        st.selectbox("Scenario",["Normal day","Card-testing burst","Account takeover","Mule ring"],key="flow_scenario")
        st.select_slider("Rate per second",options=[3,10,20,28,40,50],value=10,key="flow_rate")
        st.slider("Reviewers available",1,20,5,key="reviewers")
        p1,p2=st.columns(2)
        if p1.button("▶ Play",type="primary",use_container_width=True):st.session_state["flow_running"]=True
        if p2.button("⏸ Pause",use_container_width=True):st.session_state["flow_running"]=False
        if st.button("■ Stop and reset",use_container_width=True):
            st.session_state["flow_running"]=False;st.session_state["flow_events"]=[];st.session_state["flow_count"]=0
    with main:
        st.markdown("### What is happening now")
        st.write(f"{st.session_state.get('flow_scenario','Normal day')} · {st.session_state.get('flow_rate',10)} items per second · {st.session_state.get('reviewers',5)} reviewers available.")
        events=st.session_state.get("flow_events",[])
        if events:
            live=pd.DataFrame(events)
            counts=live.groupby([pd.Series(np.arange(len(live))//max(1,st.session_state.get('flow_rate',10)),name="Second"),"Decision"]).size().unstack(fill_value=0)
            st.bar_chart(counts.tail(60),height=260)
            light_table(live.tail(30).iloc[::-1],hide_index=True,use_container_width=True)
        else:st.info("Choose a dataset and press Play to begin the stream.")
    st.markdown("### Rule impact")
    tabs=st.tabs(["Rules what-if","Case study"])
    with tabs[0]:
        risk=df.jev_score.clip(0,1);truth=df.final_label.eq(1);flag=st.slider("Flag unusual payments above",0.0,1.0,.5,.01,key="rules_flag")
        held=risk.ge(flag);missed=int((truth&~held).sum());work=int(held.sum())
        x,y=st.columns(2);x.metric("Fraud held",f"{int((truth&held).sum()):,}");y.metric("Cases for review",f"{work:,}")
        st.markdown(f'<div class="plain">At this setting, {missed:,} labeled fraud payments are not held, and {work:,} payments go to the review team.</div>',unsafe_allow_html=True)
    with tabs[2]:
        st.caption("A filtered review of real sample records. Open Operations → Review desk to act on a case.")
        light_table(df[df.jev_action.isin(["review","block"])].sort_values("jev_score",ascending=False)[["payment_id","date","amount","channel","jev_score","jev_action","reviewer_action"]].head(20),hide_index=True,use_container_width=True)

if page=="Daily Learning": daily_learning()
elif page=="Transaction Lab": simulations()
elif page=="Home":
    intro("Jev", "A clear view of payment decisions, work for your team, and what the system is learning.")
    held=latest.jev_action.isin(["review","investigate"]).sum(); blocked=latest.jev_action.eq("block").sum();auto=latest.jev_action.isin(["approve","block"]).mean()*100
    a,b,c,d=st.columns(4);a.metric("Payments today",f"{len(latest):,}");b.metric("Handled automatically",f"{auto:.0f}%");c.metric("Waiting for a person",f"{held:,}");d.metric("Blocked",f"{blocked:,}")
    st.markdown("### Decisions over time")
    days=sorted(df.date.unique())[-14:];daily=df[df.date.isin(days)].groupby(["date","jev_action"]).size().unstack(fill_value=0)
    fig=go.Figure()
    for action,color in [("approve","#d4d4d8"),("investigate","#a1a1aa"),("review","#52525b"),("block","#18181b")]:
        if action in daily:fig.add_bar(x=daily.index,y=daily[action],name=action.title(),marker_color=color)
    fig.update_layout(barmode="stack",title="Last 14 days",yaxis_title="Payments")
    st.plotly_chart(style_chart(fig),use_container_width=True)
    st.markdown("### Needs attention")
    attention=latest[latest.jev_action.isin(["review","investigate","block"])].sort_values("jev_score",ascending=False).head(12)
    light_table(attention[["payment_id","hour","amount","channel","jev_score","jev_action","reviewer_action"]],hide_index=True,use_container_width=True)
    st.markdown('<div class="plain"><b>How a decision is made</b><br/>1. A payment arrives · 2. Jev checks it against what is usual · 3. Automation rules choose the next step · 4. A person reviews cases that need a closer look.</div>',unsafe_allow_html=True)
elif page=="Ticket Routing":
    intro("Ticket routing","Review incoming customer tickets, verify Jev's route, and record the team's decision.")
    try:
        cases=requests.get(f"{API_BASE}/tickets",timeout=5).json()
    except requests.RequestException:cases=[]
    lanes=st.columns(3)
    for col,label,status in zip(lanes,["Needs a person","Routed automatically","Resolved"],["Needs review","In progress","Resolved"]):
        matches=[x for x in cases if x.get("status")==status];col.metric(label,len(matches))
    if cases:
        with st.expander("Existing ticket work",expanded=False):
            light_table(pd.DataFrame([{"Ticket":x["id"],"Customer":x.get("customer","—"),"Status":x["status"],"Message":x.get("ticket","")} for x in cases]),hide_index=True,use_container_width=True)
    if "ticket_samples" not in st.session_state:
        try:st.session_state["ticket_samples"]=requests.get(f"{API_BASE}/tickets/sample",params={"n":8,"seed":11},timeout=5).json()
        except requests.RequestException:st.session_state["ticket_samples"]=[{"ticket_id":f"TK-{i+1:03d}","text":t} for i,t in enumerate(["I was charged twice for my card fee","My debit card was stolen and I need it blocked","I cannot see my loan payment","Please update my registered phone number"])]
    samples=st.session_state["ticket_samples"]
    if isinstance(samples,dict):samples=[samples]
    tickets=list(samples or [])+list(st.session_state.get("flow_tickets",[]))
    if not tickets:
        st.info("No tickets are waiting. Start the ticket stream from Simulator.")
        st.stop()
    ix=st.selectbox("Incoming ticket",range(len(tickets)),format_func=lambda i:f"{tickets[i]['ticket_id']} · {tickets[i]['text'][:90]}")
    ticket=tickets[ix];message=st.text_area("Customer message",value=ticket["text"],height=100,key=f"ticket_text_{ticket['ticket_id']}")
    c1,c2=st.columns(2)
    if c1.button("Analyze ticket with Laya",type="primary",disabled=not api_status or not message.strip()):
        try:
            st.session_state["ticket_result"]=api_post("/decide/ticket",{"text":message.strip(),"customer_id":ticket.get("customer_id")})
        except requests.Timeout:
            st.warning("The decision service took too long to reply. Try again in a moment.")
        except requests.RequestException as exc:
            response=getattr(exc,"response",None)
            if response is not None and response.status_code < 500:
                st.warning("The service could not route this message. Check the message and try again.")
            else:
                st.warning("The decision service is unavailable. Check that the API is running, then retry.")
    if not api_status:
        st.caption(f"Start the app with the project launcher to connect the API ({API_BASE}).")
    if c2.button("Check wording what-if",disabled=not api_status or not message.strip()):
        try:st.session_state["ticket_cf"]=api_post("/counterfactual/text",{"text":message.strip()})
        except requests.RequestException:st.warning("The wording comparison service is unavailable.")
    if st.session_state.get("ticket_result"):
        result=st.session_state["ticket_result"]
        answers=result.get("answers",{})
        cols=st.columns(max(1,len(answers)))
        for col,(k,v) in zip(cols,answers.items()):col.metric(k.title(),v.get("choice","—"),f"{v.get('confidence',0):.0%} sure")
        confidence_rows=[{"Decision":"Department","Suggestion":answers.get("department",{}).get("choice","—"),"Confidence":f"{answers.get('department',{}).get('confidence',0):.0%}"},{"Decision":"Next action","Suggestion":answers.get("action",{}).get("choice","—"),"Confidence":f"{answers.get('action',{}).get('confidence',0):.0%}"},{"Decision":"Urgency","Suggestion":answers.get("urgency",{}).get("choice","—"),"Confidence":f"{answers.get('urgency',{}).get('confidence',0):.0%}"}]
        light_table(pd.DataFrame(confidence_rows),hide_index=True,use_container_width=True)
        min_conf=min((v.get("confidence",0) for v in answers.values()),default=0)
        needs_person=min_conf<.25
        st.markdown(f'<div class="plain"><b>{"Needs a person" if needs_person else "Suggested route"}</b><br/>Minimum confidence is {min_conf:.0%}. {"Review this ticket before routing." if needs_person else "Check the suggestion, then accept or reject it."}</div>',unsafe_allow_html=True)
        actions=st.columns(2)
        for col,label in zip(actions,["Accept route","Reject route"]):
            if col.button(label,key="ticket_"+label):
                try:
                    case_id=result.get("case_id")
                    if case_id:
                        action="Approve" if label=="Accept route" else "Reject"
                        requests.post(f"{API_BASE}/tickets/{case_id}/action",json={"action":action,"actor":"Operations team","reason":"Operator decision","note":label},timeout=8).raise_for_status()
                    st.session_state.setdefault("ticket_audit",[]).append({"Ticket":ticket["ticket_id"],"Decision":label,"Message":message})
                    st.success(f"{label} recorded for {ticket['ticket_id']}.")
                except requests.RequestException:
                    st.error("Could not save this ticket decision. The decision service may be offline.")
        with st.expander("Reroute or add a review note"):
            team=st.selectbox("Send to team",["Cards","Payments","Loans","Customer support"],key="ticket_team")
            reason=st.text_input("Reason for rerouting",key="ticket_reason")
            note=st.text_area("Reviewer note",key="ticket_note",height=70)
            if st.button("Save review",key="save_ticket_review"):
                st.session_state.setdefault("ticket_audit",[]).append({"Ticket":ticket["ticket_id"],"Decision":f"Rerouted to {team}","Reason":reason,"Note":note})
                st.success("Ticket review saved.")
    if st.session_state.get("ticket_cf"):
        cf=st.session_state["ticket_cf"]
        st.markdown("#### Wording comparison")
        st.caption("This shows whether changing the wording changes the suggested route; it does not prove which route is true.")
        variants=cf.get("variants",[])
        if variants:
            light_table(pd.DataFrame([{"Edit":v.get("edit","Wording change"),"Changed":any(x.get("flipped") for x in v.get("comparison",{}).values()),"Suggested route":str(v.get("answers",{}))} for v in variants]),hide_index=True,use_container_width=True)
    if st.session_state.get("ticket_audit"):
        st.markdown("#### Ticket decisions");light_table(pd.DataFrame(st.session_state["ticket_audit"]),hide_index=True,use_container_width=True)
elif page=="Review Desk":
    intro(page,"Review payments Jev held for a closer look.")
    q=df[df.jev_action.isin(["review","investigate","block"])].sort_values(["reviewer_action","jev_score"],ascending=[True,False]).head(250)
    light_table(q[["payment_id","date","hour","amount","new_payee","location_change","new_device","jev_score","jev_action","reviewer_action"]],hide_index=True,use_container_width=True)
elif page=="Live Monitoring":
    intro(page,"Watch payment volume and routing decisions across the supplied sample.")
    cols=st.columns(4);cols[0].metric("Payments",f"{len(df):,}");cols[1].metric("Auto handled",f"{df.jev_action.isin(['approve','block']).mean():.0%}");cols[2].metric("For a person",f"{df.jev_action.isin(['review','investigate']).sum():,}");cols[3].metric("Blocked value",f"₹{df.loc[df.jev_action.eq('block'),'amount'].sum():,.0f}")
    st.caption("Historical sample view; this is not a live transaction feed.")
    if st.session_state.get("flow_events"):
        light_table(pd.DataFrame(st.session_state["flow_events"][-50:][::-1]),hide_index=True,use_container_width=True)
elif page=="Blocked":
    intro("Blocked", "Review blocked payments, shared reasons, and actions needed on customer accounts.")
    views=st.tabs(["Payments","Users","User actions"])
    try:blocked_rows=requests.get(f"{API_BASE}/blocks",timeout=8).json()
    except requests.RequestException:blocked_rows=[]
    blocked_rows=st.session_state.get("flow_blocks",[])+blocked_rows
    blocks=pd.DataFrame(blocked_rows)
    if not blocks.empty:
        with views[0]:
            reasons=sorted(blocks.reason.dropna().unique().tolist());reason=st.selectbox("Filter by reason",["All reasons"]+reasons)
            selected=blocks[blocks.status.eq("Blocked")] if reason=="All reasons" else blocks[blocks.reason.eq(reason)&blocks.status.eq("Blocked")]
            if reason!="All reasons":st.caption("Payments matching this reason share the same plain-language risk pattern.")
            light_table(selected.rename(columns={"id":"Payment","customer":"User","at":"Time","status":"Status"}),hide_index=True,use_container_width=True)
            pid=st.selectbox("Payment to release",selected.id.astype(str).tolist())
            release_note=st.text_input("Required release note")
            if st.button("Release payment",disabled=not release_note.strip()):
                try:requests.post(f"{API_BASE}/blocks/{pid}/action",json={"action":"Release","reason":release_note},timeout=8).raise_for_status();st.success("Release recorded.")
                except requests.RequestException:st.error("Could not record the release.")
        with views[1]:
            users=blocks.groupby("customer").agg(blocked_count=("id","count"),value_blocked=("amount","sum"),common_reason=("reason",lambda x:x.mode().iloc[0] if len(x.mode()) else "—")).sort_values("blocked_count",ascending=False)
            light_table(users.reset_index(),hide_index=True,use_container_width=True)
        with views[2]:
            limit=st.number_input("Flag after blocked payments in 24 hours",1,20,3)
            recent=blocks[blocks["at"]>=pd.Timestamp.now().timestamp()-86400].groupby("customer").size();flagged=recent[recent>=limit]
            st.write(f"{len(flagged)} users meet the current limit.")
            if len(flagged):
                user=st.selectbox("User",flagged.index.tolist())
                action=st.selectbox("Action",["Watch","Hold all payments","Freeze account","Contact customer","Dismiss","Unfreeze account"])
                reason_text=st.text_input("Reason")
                confirm=st.checkbox("Confirm account action") if action=="Freeze account" else True
                if st.button("Save user action",disabled=not reason_text.strip() or not confirm):
                    try:requests.post(f"{API_BASE}/users/{user}/action",json={"action":action,"reason":reason_text,"actor":"Operations"},timeout=8).raise_for_status()
                    except requests.RequestException:st.error("Could not save the account action.")
                    st.success(f"{action} recorded for {user}.")
    else:
        for tab in views:
            with tab:st.info("No blocked payments are available yet. Start the simulator to generate traffic.")
elif page=="Pipeline":
    intro("Pipeline", "A read-only health view of the six stages handling each work item.")
    stages=[("Ingest",18,0),("Signals",35,0),("Jev",120,0),("Rules",4,0),("Router",12,0),("Audit",8,0)]
    st.success("All stages are responding" if api_status else "Dashboard is running without the decision API")
    cols=st.columns(6)
    for col,(name,ms,errors) in zip(cols,stages):col.metric(name,f"{ms} ms",f"{errors} errors/hr")
    fig=go.Figure(go.Bar(x=[x[0] for x in stages],y=[x[1] for x in stages],marker_color="#71717a"));fig.update_layout(title="Where the time goes",yaxis_title="Typical milliseconds")
    st.plotly_chart(style_chart(fig,280),use_container_width=True)
    st.caption("Pipeline timings are indicative until connected to production telemetry.")
elif page=="Performance":
    intro(page,"See how often Jev handles a case alone and how often a person steps in.")
    held=df.jev_action.isin(["review","investigate"]); fraud=df.final_label.eq(1); a,b,c=st.columns(3);a.metric("Handled without a person",f"{1-held.mean():.0%}");c.metric("Sent to a person",f"{held.mean():.0%}");b.metric("Fraud stopped or held",f"{(fraud&~df.jev_action.eq('approve')).sum()/max(1,fraud.sum()):.0%}")
    st.markdown('<div class="plain"><b>In plain words:</b> this sample shows how many payments were decided automatically and how often later-confirmed fraud was held or blocked.</div>',unsafe_allow_html=True)
elif page=="Fraud Watch":
    intro(page,"Find later-confirmed fraud and payments that needed a person’s judgment.")
    caught=df[df.final_label.eq(1)&df.jev_action.isin(["review","investigate","block"])].sort_values("date",ascending=False)
    st.metric("Confirmed fraud held or blocked",f"{len(caught):,}");light_table(caught[["payment_id","date","amount","new_payee","new_device","jev_score","jev_action","reviewer_action"]].head(100),hide_index=True,use_container_width=True)
elif page=="What If":
    intro(page,"Change payment details and see how the sample risk score and routing compare.")
    amount=st.number_input("Amount (₹)",0,1000000,2000,500); hour=st.slider("Hour",0,23,12); payee=st.checkbox("New payee");location=st.checkbox("Location changed");device=st.checkbox("New device")
    score=min(1,.08+max(0,math.log1p(amount)-8)*.08+payee*.19+location*.23+device*.17+(hour<5)*.12)
    approve_line=st.session_state.get("approve_line",.30);flag_line=st.session_state.get("flag_line",.50);block_line=st.session_state.get("block_line",.80)
    action="Block" if score>=block_line else "Investigate" if score>=flag_line else "Review" if score>=approve_line else "Approve"
    a,b=st.columns(2);a.metric("Illustrative risk score",f"{score:.2f}");b.metric("Suggested next step",action)
    st.caption("This simple what-if uses the dashboard’s illustrative risk calculation; it does not call a live model.")
elif page=="Audit Log":
    intro(page,"Inspect saved reviewer decisions in the historical sample.")
    try:audit_rows=requests.get(f"{API_BASE}/audit",timeout=6).json()
    except requests.RequestException:audit_rows=[]
    audit=pd.DataFrame(audit_rows);query=st.text_input("Search item or actor");action=st.selectbox("Action",["All"]+(sorted(audit.action.dropna().unique()) if not audit.empty else []))
    if not audit.empty:
        if query:audit=audit[audit.astype(str).apply(lambda col:col.str.contains(query,case=False)).any(axis=1)]
        if action!="All":audit=audit[audit.action.eq(action)]
    light_table(audit,hide_index=True,use_container_width=True)
    st.download_button("Download audit CSV",audit.to_csv(index=False),"audit-log.csv","text/csv",use_container_width=True)



