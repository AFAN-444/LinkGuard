import html
import re
from urllib.parse import urlparse
import pandas as pd, streamlit as st, tldextract
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline

@st.cache_resource
def train():
    df = pd.read_csv("dataset_B_05_2020.csv")
    model = make_pipeline(TfidfVectorizer(analyzer="char", ngram_range=(3, 5), min_df=2),
                          LogisticRegression(max_iter=3000, C=5))
    return model.fit(df.url, df.status == "phishing")

# Popular domains list; newer sites are missing, so a few are added manually
TRUSTED = set(open("top_domains.txt").read().split()) | {"claude.ai", "anthropic.com", "chatgpt.com", "openai.com"}
# Anyone can create pages/files here, so the domain alone is not trusted
USER_CONTENT = {"sites.google.com", "docs.google.com", "drive.google.com", "forms.gle", "bit.ly",
                "tinyurl.com", "t.co", "goo.gl", "is.gd", "cutt.ly", "dropbox.com", "000webhostapp.com"}
extract = tldextract.TLDExtract(suffix_list_urls=(), include_psl_private_domains=True)

def judge(url, model):
    host = (urlparse(url).hostname or "").lower()
    domain = extract(host).top_domain_under_public_suffix
    score = model.predict_proba([url])[0, 1]
    if host in USER_CONTENT or domain in USER_CONTENT:
        return "shak", "Anyone can create a page or link on this site", score
    if domain in TRUSTED:
        return "real", f"{domain} is a well-known domain", score
    if score > 0.9:
        return "fake", "The domain is unknown and the link looks like phishing", score
    if score > 0.5:
        return "shak", "The domain is unknown, so we cannot be sure", score
    return "real", "No signs of phishing found", score

def warnings_for(url):
    host = urlparse(url).hostname or ""
    checks = [
        (url.startswith("http://"), "Not using HTTPS"),
        (re.fullmatch(r"[\d.]+", host), "IP address used instead of a domain name"),
        ("@" in url, "Link contains an @ symbol"),
        (host.count(".") >= 3, "Too many subdomains"),
        (host.count("-") >= 2, "Multiple hyphens in the domain"),
        (len(url) > 75, "Link is very long"),
        (re.search(r"login|signin|verify|secure|account|update", url, re.I), "Contains words like login/verify"),
    ]
    return [msg for hit, msg in checks if hit]

st.set_page_config(page_title="LinkGuard", page_icon="🛡️")

st.markdown("""<style>
.stApp {background:linear-gradient(-45deg,#0b1023,#1b1450,#06303f,#0b1023); background-size:400% 400%; animation:bg 16s ease infinite; color:#eef2ff;}
header[data-testid="stHeader"] {background:transparent;}
.block-container {max-width:760px; padding-top:3rem;}
.hero {text-align:center; animation:up .8s ease both;}
.shield {font-size:74px; display:inline-block; animation:float 3s ease-in-out infinite; filter:drop-shadow(0 0 22px #22d3ee);}
.title {font-size:3rem; font-weight:800; background:linear-gradient(90deg,#22d3ee,#a78bfa,#f472b6,#22d3ee); background-size:300%; -webkit-background-clip:text; background-clip:text; color:transparent; animation:shine 6s linear infinite;}
.sub {color:#b6c2e2; margin-bottom:24px;}
div[data-testid="stForm"] {background:rgba(255,255,255,.07); border:1px solid rgba(255,255,255,.15); border-radius:22px; padding:24px; backdrop-filter:blur(12px); animation:up 1s ease both;}
div[data-testid="stTextInput"] input {background:#fff; color:#0f172a; caret-color:#0f172a; font-size:1.05rem;}
div[data-testid="stFormSubmitButton"] button {width:100%; height:3.2rem; border:0; border-radius:14px; background:linear-gradient(90deg,#06b6d4,#7c3aed); color:#fff; font-weight:700; transition:.25s;}
div[data-testid="stFormSubmitButton"] button:hover {transform:translateY(-3px); box-shadow:0 10px 28px #7c3aed99; color:#fff;}
.card {--c:#22c55e; text-align:center; margin-top:24px; padding:28px; border-radius:22px; background:rgba(255,255,255,.08); border:2px solid var(--c); box-shadow:0 0 34px color-mix(in srgb,var(--c) 45%,transparent); animation:pop .6s cubic-bezier(.2,1.5,.4,1) both;}
.fake {--c:#ef4444; animation:pop .6s both, shake .5s .6s 2;}
.shak {--c:#f59e0b;}
.icon {width:84px; height:84px; line-height:84px; margin:auto; border-radius:50%; background:var(--c); color:#fff; font-size:44px; font-weight:800; animation:pulse 1.6s infinite;}
.card h2 {color:var(--c); margin:12px 0 4px;}
.host {color:#b6c2e2; word-break:break-all;}
.bar {height:12px; border-radius:9px; background:#ffffff22; overflow:hidden; margin-top:16px;}
.bar div {height:100%; background:var(--c); animation:fill 1.2s ease both;}
.tip {background:#ffffff10; border-left:4px solid #f59e0b; padding:10px 14px; border-radius:10px; margin-top:10px; animation:up .6s ease both;}
.foot {text-align:center; color:#94a3b8; margin-top:28px; font-size:.85rem;}
@keyframes bg {0%,100%{background-position:0 50%}50%{background-position:100% 50%}}
@keyframes up {from{opacity:0; transform:translateY(24px)}to{opacity:1; transform:none}}
@keyframes float {50%{transform:translateY(-10px)}}
@keyframes shine {to{background-position:300%}}
@keyframes pop {from{opacity:0; transform:scale(.7)}to{opacity:1; transform:scale(1)}}
@keyframes shake {25%{transform:translateX(-8px)}75%{transform:translateX(8px)}}
@keyframes pulse {0%{box-shadow:0 0 0 0 var(--c)}100%{box-shadow:0 0 0 22px transparent}}
@keyframes fill {from{width:0}}
</style>
<div class="hero"><div class="shield">🛡️</div><div class="title">LinkGuard</div>
<p class="sub">Check a link before you open it</p></div>""", unsafe_allow_html=True)

with st.form("link_checker"):
    url = st.text_input("Website link", placeholder="🔗 example.com or https://example.com",
                        label_visibility="collapsed").strip()
    submit = st.form_submit_button("🔍 Check Link")

if submit:
    if not url:
        st.warning("Please enter a website link first.")
    else:
        if "://" not in url:
            url = "https://" + url
        try:
            with st.spinner("Scanning..."):
                verdict, reason, score = judge(url, train())
        except ValueError:
            st.warning("This link is not in a valid format.")
            st.stop()
        label, icon = {"real": ("Looks REAL", "✓"), "fake": ("FAKE / Phishing", "!"),
                       "shak": ("SUSPICIOUS link", "?")}[verdict]
        meter = "" if verdict == "real" else (
            f'<div class="bar"><div style="width:{score:.0%}"></div></div><b>Model risk score: {score:.0%}</b>')
        host = html.escape(urlparse(url).hostname or url)
        st.markdown(f'<div class="card {verdict}"><div class="icon">{icon}</div><h2>{label}</h2>'
                    f'<div class="host">{host}</div><p>{html.escape(reason)}</p>{meter}</div>',
                    unsafe_allow_html=True)
        if verdict != "real":
            for w in warnings_for(url):
                st.markdown(f'<div class="tip">⚠️ {w}</div>', unsafe_allow_html=True)

st.markdown('<div class="foot">This is an estimate, not a guarantee. If in doubt, do not open the link.</div>', unsafe_allow_html=True)