---
title: Y&S Recap Server
emoji: 🎬
colorFrom: yellow
colorTo: blue
sdk: docker
app_port: 7860
pinned: false
---

# 🎬 Y&S Recap — ကိုယ့် Recap Website (အခမဲ့ စမ်းသုံးရန်)

Video တင်လိုက် → အသံထုတ် → စာသားပြောင်း → မြန်မာ Narration ရေး →
သီဟအသံထုတ် → Timeline ချိန်ညှိ (စကားပြောအပိုင်း တိတိကျကျ၊ မပြောတဲ့အပိုင်း
မြန်မြန်ကျော်) → FastRender → Video သိမ်း။ မူရင်းအသံ 0%၊ ခေါင်းစဉ်အဝါ +
မြန်မာစာတန်းထိုး။

**ပိုက်ဆံ လုံးဝ မကုန်တဲ့ နည်းလမ်း ၃ ခု** (အပေါ်ဆုံးက အလွယ်ဆုံး):

---

## နည်း ၁ — Hugging Face Spaces (အခမဲ့၊ အကြံပြုသည်) ⭐

ကိုယ့် Website Link ရမယ်၊ ဖုန်းကနေ ဝင်သုံးလို့ရတယ်။

1. https://huggingface.co မှာ အခမဲ့ Account ဖွင့်ပါ (Google နဲ့ ဝင်လို့ရတယ်)
2. ညာဘက်အပေါ် **+ New** → **Space** ကို နှိပ်ပါ
3. Space name: `ys-recap` လို့ ပေးပါ
4. License: `mit` ရွေးပါ
5. **Select the Space SDK: Docker** → **Blank** ရွေးပါ
6. Hardware: **CPU basic · FREE** (2 vCPU / 16GB) ရွေးပါ
7. Visibility: **Private** ရွေးပါ (ကိုယ်တစ်ယောက်ပဲ သုံးမှာမို့)
8. **Create Space** နှိပ်ပါ
9. Space ပွင့်လာရင် **Files** tab → **+ Add file** → **Upload files** နဲ့
   ဒီ Folder ထဲက ဖိုင်အားလုံး တင်ပါ
   (`app.py`, `Dockerfile`, `requirements.txt`, `README.md`,
    `static/index.html`, `fonts/` ထဲက font ၂ ဖိုင်)
   - Folder အတိုင်း တင်လို့မရရင် ဖိုင်ချင်းစီ တင်ပြီး နာမည်မှာ
     `static/index.html` လို လမ်းကြောင်း ပါအောင် ရေးပါ
10. တင်ပြီးရင် အလိုအလျောက် Build လုပ်မယ် (၅-၁၀ မိနစ် ကြာနိုင်တယ်)
11. Build ပြီးရင် ကိုယ့် Link က ဒီလိုပုံစံ ဖြစ်မယ်:
    `https://huggingface.co/spaces/<ကိုယ့်နာမည်>/ys-recap`
12. Website ပွင့်ရင် Gemini ဒါမှမဟုတ် OpenRouter ရွေး → ကိုယ့် Key ကူးထည့် → Video တင် → Recap လုပ်မယ်

### အခမဲ့ Space ရဲ့ အားနည်းချက် (ရိုးရိုးသားသား)
- **Sleep**: မသုံးတာ ကြာရင် အိပ်ပျော်သွားတယ်။ ပြန်ဝင်ရင် နိုးဖို့
  ၁-၂ မိနစ် စောင့်ရတယ်။
- **Queue/နှေး**: CPU အခမဲ့မို့ ၅ မိနစ် Video တစ်ပုဒ်ကို
  စာသားပြောင်းတာ + Render အပါအဝင် **၁၀-၂၀ မိနစ်** ကြာနိုင်တယ်။
- **ဖိုင် မသိမ်းဘူး**: Space restart ဖြစ်ရင် Job ဖိုင်တွေ ပျောက်တယ်။
  ပြီးတာနဲ့ MP4 ကို ချက်ချင်း Download ဆွဲပါ။
- Video အရမ်းရှည်ရင် (၁၀ မိနစ်ကျော်) Timeout ဖြစ်နိုင်တယ်။
  **၃-၆ မိနစ် အပိုင်းတွေ** ခွဲတင်တာ အကောင်းဆုံးပဲ။

---

## နည်း ၂ — ကိုယ့်ကွန်ပျူတာမှာ Run (အခမဲ့၊ အမြန်ဆုံး)

ကွန်ပျူတာ ရှိရင် ဒီနည်းက အမြန်ဆုံးနဲ့ အတည်ငြိမ်ဆုံးပဲ။
ဖုန်းနဲ့ တစ်အိမ်ထဲ Wi-Fi တူရင် ဖုန်းကနေပါ ဝင်သုံးလို့ရတယ်။

Docker ရှိရင် တစ်ကြောင်းထဲ:
```bash
docker compose up --build
```
ပြီးရင် Browser မှာ `http://localhost:7860` ဖွင့်ပါ။
ဖုန်းကနေ ဝင်ချင်ရင် ကွန်ပျူတာ IP ကို သုံးပါ: `http://192.168.x.x:7860`

Docker မရှိရင် (Python 3.12 + ffmpeg လိုတယ်):
```bash
pip install -r requirements.txt
python app.py
```

---

## နည်း ၃ — Google Colab (အခမဲ့၊ ဖုန်းနဲ့သုံးရန် အကြံပြုသည်) ⭐

ဖုန်းပဲရှိပြီး ပိုက်ဆံ မကုန်ချင်ရင် ဒီနည်းက အဆင်ပြေဆုံးပဲ။
အသင့် Notebook နဲ့ လမ်းညွှန် ပါပြီးသား:
- `recap-colab.ipynb` — Colab မှာ တင်ပြီး Cell ၁-၃ Run ရုံ
- `recap-colab-guide.txt` — ဖုန်းနဲ့ အဆင့်လိုက် သုံးနည်း (မြန်မာ)

အကျဉ်းချုပ်:
1. colab.research.google.com မှာ `recap-colab.ipynb` တင်ပါ
2. Runtime → Change runtime type → **T4 GPU** ရွေးပါ
3. Cell ၁ Run → `recap-server.zip` တင်ပါ
4. Cell ၂ Run → လိုအပ်တာတွေ သွင်းမယ် (GPU ရှိရင် Whisper ကို
   `WHISPER_DEVICE=cuda`, `WHISPER_COMPUTE=float16` နဲ့ မြန်မြန် Run မယ်)
5. Cell ၃ Run → Cloudflare အခမဲ့ Tunnel Link ပေါ်လာမယ်၊
   အဲ့ Link ကို ဖုန်း Browser မှာ နှိပ်ပြီး Website သုံးပါ
6. Key ကို Notebook ထဲ မထည့်ပါနဲ့ — Website ထဲမှာပဲ ထည့်ပါ

### Colab အားနည်းချက် (ရိုးရိုးသားသား)
- **Session ပိတ်တတ်တယ်**: မသုံးတာ ကြာရင် idle disconnect ဖြစ်တယ်၊
  Session က နာရီပိုင်းပဲ ခံတယ်။
- **Link ပြောင်းတယ်**: တစ်ခါ Run တိုင်း Link အသစ် ရတယ်။
- **ဖိုင် ပျောက်တယ်**: Session ပိတ်ရင် ပြီးသား Video ပျောက်တယ် —
  ပြီးတာနဲ့ ချက်ချင်း Download ဆွဲပါ။
- အခမဲ့ GPU သုံးချိန် တစ်နေ့ အကန့်အသတ် ရှိတယ်။

---

## Narration AI — Gemini ဒါမှမဟုတ် OpenRouter 🔑
Website ထဲမှာ နှစ်မျိုးလုံး ရွေးသုံးလို့ရတယ်။ တစ်ခုရဲ့ limit ကုန်ရင်
နောက်တစ်ခုကို ပြောင်းသုံးရုံပဲ။

### Gemini Key အခမဲ့ ရယူရန် (အကြံပြုသည်)
1. https://aistudio.google.com ကို ဖွင့်ပြီး ကိုယ့် Google Account နဲ့ ဝင်ပါ
2. **Get API key** → **Create API key** ကို နှိပ်ပါ
3. ရလာတဲ့ Key (`AIza...` နဲ့ စတယ်) ကို ကူးပြီး Website ထဲ
   Provider = **Gemini** ရွေးပြီး ကူးထည့်ပါ
4. Model က `gemini-2.5-flash` အတိုင်း ထားပါ
- **အခမဲ့ limit အမှန်အတိုင်း**: Gemini free tier က တစ်မိနစ် အကြိမ်ရေ၊
  တစ်နေ့ အကြိမ်ရေနဲ့ ကန့်သတ်ထားတယ် (Model အလိုက် ကွာတယ်၊ Google က
  အချိန်နဲ့အမျှ ပြောင်းနိုင်တယ်)။ Limit ကုန်ရင် error ပြမယ် — ခဏစောင့်ပြီး
  ထပ်ကြိုးစားပါ၊ ဒါမှမဟုတ် OpenRouter ကို ပြောင်းသုံးပါ။ ပိုက်ဆံ မကုန်ပါ။

### OpenRouter Key
- https://openrouter.ai မှာ Account ဖွင့်ပြီး Key ယူပါ
- Provider = **OpenRouter**၊ Model = `openrouter/free`
- Free Model က တစ်နေ့ အကြိမ် ၅၀ အထိ အခမဲ့ရတယ်။
  ကုန်ရင် မြန်မာအချိန် မနက် ၆:၃၀ မှာ ပြန်ရတယ်။

## Key လုံခြုံရေး 🔐
- Key ကို Website ထဲ ကူးထည့်ရတယ်။ Key က **ကိုယ့် Browser
  ထဲမှာပဲ** သိမ်းတယ် (localStorage)၊ Server ပေါ် မသိမ်းဘူး၊ Log ထဲ မပါဘူး။
- Key ကို Chat ထဲ၊ သူများကို လုံးဝ မပို့ပါနဲ့။

## ရွေးလို့ရတဲ့ Settings ⚙️
- **အချိုးအစား**: 9:16 (1080x1920) / 16:9 (1920x1080) / 1:1 (1080x1080) /
  မူရင်းအတိုင်း။ အချိုးမကိုက်ရင် **Blur နောက်ခံ** (ပုံမဖြတ်ဘဲ နောက်ခံဝါး) /
  Crop ဖြည့် / အမည်းဘောင် ရွေးလို့ရတယ်။
- **အသံ**: **သီဟ (Thiha) အမျိုးသားအသံ** အဓိက၊ နီလာ အမျိုးသမီးအသံ၊
  Google အသံ။ **အမြန်နှုန်း** 0.8x-1.3x၊ **ပီသမှု** ပုံမှန်/ကြည်လင်/အကြည်ဆုံး
  (EQ + အသံအတိုးအကျယ် -14 LUFS ညှိပေးတယ်)၊ Pitch -10..+10။
  သီဟအသံ ဆက်သွယ်လို့ မရရင် Google အသံကို အစားထိုးသုံးပြီး
  Website မှာ **အသိပေးတယ်** — တိတ်တိတ်လေး မပြောင်းဘူး။
- **စကားမပြောတဲ့အပိုင်း**: Transcript ကနေ ပြော/မပြော ခွဲပြီး၊ ပြောတဲ့အပိုင်းကို
  Narration နဲ့ တိတိကျကျ ချိန်ညှိပြတယ်၊ မပြောတဲ့အပိုင်းကို 2x/3x/4x
  မြန်ကျော်တယ် (တစ်ပိုင်း အများဆုံး ၄ စက္ကန့်) ဒါမှမဟုတ် ဖြတ်ထုတ်လို့ရတယ်။
  Timeline စာရင်းကို ပြီးရင် Website နဲ့ `narration.txt` မှာ ပြတယ်။
- **FastRender**: Fast / Balanced / Quality ရွေးလို့ရတယ်။ GPU ရှိတဲ့
  ကွန်ပျူတာမှာ Run ရင် Hardware encoder (NVENC/QuickSync/VideoToolbox)
  အလိုအလျောက် စမ်းပြီး သုံးတယ်၊ မရှိရင် CPU (libx264) သုံးတယ်။
  **အမှန်အတိုင်း**: Render က Website Run နေတဲ့ Server/ကွန်ပျူတာမှာ
  လုပ်တာပါ — ဖုန်း Browser တစ်ခုထဲနဲ့ Hardware Render လုပ်လို့ မရဘူး။
  အခမဲ့ Server (CPU) မှာ နှေးနိုင်တယ်၊ ကိုယ့်ကွန်ပျူတာ GPU နဲ့ဆို မြန်မယ်။
  ပြီးရင် **Video သိမ်းမယ်** ခလုတ်နဲ့ ဖုန်းထဲ သိမ်းရုံပဲ။

## နောက်မှ အဆင့်မြှင့်ချင်ရင် (ပိုက်ဆံကုန်တယ်၊ အခုမလိုဘူး)
နေ့တိုင်း Video အများကြီး လုပ်လာပြီး အခမဲ့နည်းတွေ နှေးလွန်းရင်
VPS တစ်လုံး ငှားလို့ရတယ် (Hetzner/Contabo တစ်လ $5-10 ဝန်းကျင်)။
ဒီ Folder ကိုပဲ Server ပေါ် တင်ပြီး `docker compose up -d` လုပ်ရုံပဲ။
Domain + HTTPS လိုချင်ရင် Caddy နဲ့ လွယ်လွယ်ရတယ်:
```
recap.example.com {
    reverse_proxy localhost:7860
}
```

## Settings (Environment Variables)
| နာမည် | Default | အဓိပ္ပာယ် |
|---|---|---|
| `PORT` | 7860 | Website Port — Render က သူ့ဘာသာ ထည့်ပေးတယ် (10000)၊ ကိုယ်တိုင် မသတ်မှတ်ပါနဲ့ |
| `WHISPER_MODEL` | small | စာသားပြောင်း Model (tiny/base/small/medium) — ကြီးလေ တိကျလေ နှေးလေ။ **Render Free (512MB RAM) ဆို `tiny` ပဲ သုံးပါ၊ `small` ဆို Memory ပြည့်ပြီး ပျက်နိုင်တယ်** (render.yaml မှာ tiny သတ်မှတ်ထားပြီး) |
| `WHISPER_DEVICE` | cpu | cpu / cuda (Colab GPU ဆို cuda) |
| `WHISPER_COMPUTE` | int8 | int8 (CPU) / float16 (GPU) |
| `MAX_UPLOAD_MB` | 200 | Video အကြီးဆုံး အရွယ် |

Job ဖိုင်တွေက `jobs/` Folder ထဲ စုနေတယ် — နေရာပြည့်ရင် အဟောင်းတွေ
ကိုယ်တိုင် ဖျက်ပေးပါ။

---

# English summary

Self-hosted Burmese recap maker: upload MP4 → extract audio →
faster-whisper transcription → Burmese storytelling narration via
Gemini (default, `gemini-2.5-flash`, free key from aistudio.google.com)
or OpenRouter (`openrouter/free`) — your own key, pasted in UI,
browser-only storage, never logged/saved server-side →
Thiha voice (edge-tts my-MM-ThihaNeural, speed/pitch/clarity controls,
gTTS fallback always reported) → sync render (speaking parts exact,
non-speaking fast-forwarded 2x/3x/4x or trimmed, original audio 0%,
aspect 9:16/16:9/1:1/original with blur/crop/black fit, yellow title,
Burmese captions, Fast/Balanced/Quality preset, hardware encoder
NVENC/QSV/VideoToolbox auto-detected by test encode) → MP4 save.

Free solo use: deploy on **Render free** via the included `render.yaml`
Blueprint (push to GitHub → Render New → Blueprint; Docker, free plan,
Singapore, health check `/api/health`, `WHISPER_MODEL=tiny` because free
is 512 MB RAM — `small` may OOM; Render injects `PORT`, app binds
`0.0.0.0:$PORT` with 7860 fallback), or as a Hugging Face Docker Space
(port 7860), or run locally with `docker compose up --build` →
http://localhost:7860, or a temporary Google Colab session. Paid VPS is
an optional later upgrade only.

## ဘာသာပြန် Format (Gemini/OpenRouter Prompt) 📝
Transcript ကို ကြောင်းလိုက် ID ခွဲပြီး ဒီ format နဲ့ ပို့တယ်:
`ID: n | Duration: Xs | Text: "..."` — AI က မြန်မာစာသက်သက်၊
စကားပြောသလို သဘာဝကျတဲ့ ဘာသာပြန်ကို JSON နဲ့ ပြန်ပေးရတယ်:
`{"translations": [...အကြောင်းရေအတိအကျ...], "title": "...", "caption": "...", "hashtags": [5 ခု]}`
- Title: Thumbnail ခေါင်းစဉ်၊ စာလုံး ၃၀ အတွင်း၊ Emoji/Hashtag မပါ
- Caption: တစ်ကြောင်း၊ အဆုံးသတ်ကို မဖော်ဘဲ စပ်စုချင်အောင်၊ နောက်ဆုံးမှာ Emoji ၁ ခုထဲ
- Hashtag: မြန်မာ ၅ ခုအတိအကျ၊ `#fyp` မပါ
- ဘာသာပြန် အကြောင်းရေ လွဲရင် တစ်ခါ ပြန်တောင်းတယ်၊ ထပ်လွဲရင် error ပြတယ်
- တစ်ကြောင်းချင်းစီက မူရင်း ID အချိန်နဲ့ တိတိကျကျ ချိန်ညှိတယ်၊
  ကြားက မပြောတဲ့အပိုင်းတွေကို မြန်ကျော်တယ်
