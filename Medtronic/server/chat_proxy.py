"""
/**
 * @description 聊天/知识库代理后端（完整版）
 * @context 提供 DeepSeek 代理、知识库上传/分块/向量检索、RAG 合并、MCP 工具、STT 识别等接口
 * @notes 为简化依赖管理：faiss、sentence-transformers 可选；缺失时走远程嵌入或简易回退。需配合前端的端口与 CORS 配置。
 */
"""

import os
import json
import requests
from flask import Flask, request, jsonify, Response, stream_with_context
import unicodedata
import tempfile
import time
from flask_cors import CORS
import subprocess
import uuid
import threading
import numpy as np
from collections import OrderedDict
try:
    import faiss
except Exception:
    faiss = None
try:
    from sentence_transformers import SentenceTransformer
except Exception:
    SentenceTransformer = None
try:
    import PyPDF2
except Exception:
    PyPDF2 = None
import zipfile
import re
try:
    from opencc import OpenCC
    _CC_T2S = OpenCC('t2s')
except Exception:
    _CC_T2S = None

_WHISPER_MODEL = None
_FASTW_MODEL = None
_FUNASR_MODEL = None

def _get_whisper_model():
    global _WHISPER_MODEL
    if _WHISPER_MODEL is None:
        try:
            import whisper
            name = os.environ.get('WHISPER_MODEL', 'base')
            _WHISPER_MODEL = whisper.load_model(name)
        except Exception:
            _WHISPER_MODEL = None
    return _WHISPER_MODEL

def _get_faster_whisper_model():
    global _FASTW_MODEL
    if _FASTW_MODEL is None:
        try:
            from faster_whisper import WhisperModel
            name = os.environ.get('FASTER_WHISPER_MODEL', 'large-v3')
            compute = os.environ.get('FASTER_WHISPER_COMPUTE', 'int8')
            _FASTW_MODEL = WhisperModel(name, device='cpu', compute_type=compute)
        except Exception:
            _FASTW_MODEL = None
    return _FASTW_MODEL

def _get_funasr_model():
    global _FUNASR_MODEL
    if _FUNASR_MODEL is None:
        try:
            from funasr import AutoModel
            name = os.environ.get('FUNASR_MODEL', 'paraformer-zh')
            _FUNASR_MODEL = AutoModel(model=name)
        except Exception:
            _FUNASR_MODEL = None
    return _FUNASR_MODEL

app = Flask(__name__)
try:
    CORS(app, resources={r"/*": {"origins": "*"}}, supports_credentials=False)
except Exception:
    CORS(app)

@app.after_request
def _add_cors_headers(resp):
    try:
        resp.headers['Access-Control-Allow-Origin'] = '*'
        resp.headers['Access-Control-Allow-Headers'] = 'Content-Type,Authorization'
        resp.headers['Access-Control-Allow-Methods'] = 'GET,POST,PUT,DELETE,OPTIONS'
    except Exception:
        pass
    return resp

_CONFIG_PATH = os.path.join(os.path.dirname(__file__), 'config.json')

def _load_key_from_file():
    try:
        if os.path.exists(_CONFIG_PATH):
            with open(_CONFIG_PATH, 'r', encoding='utf-8') as f:
                j = json.load(f)
                k = (j.get('DEEPSEEK_API_KEY') or '').strip()
                return k
    except Exception:
        return ''
    return ''

def _save_key_to_file(k: str):
    try:
        with open(_CONFIG_PATH, 'w', encoding='utf-8') as f:
            json.dump({'DEEPSEEK_API_KEY': k}, f, ensure_ascii=False)
        return True
    except Exception:
        return False

DEEPSEEK_API_KEY = os.getenv('DEEPSEEK_API_KEY') or _load_key_from_file()
DEEPSEEK_URL = 'https://api.deepseek.com/v1/chat/completions'
DEEPSEEK_STRICT = str(os.getenv('DEEPSEEK_STRICT', 'false')).lower() in ('1','true','yes','on')
_RAG_LAST = {'rag_used': False, 'time': 0, 'query': '', 'source_count': 0, 'sources': []}

_KB_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), 'kb_store'))
_KB_META_PATH = os.path.join(_KB_DIR, 'meta.json')
_KB_VECS_PATH = os.path.join(_KB_DIR, 'vectors.npy')
_KB_FAISS_PATH = os.path.join(_KB_DIR, 'index.faiss')
_KB_LOCK = threading.Lock()
_EMBED_MODEL = None
_KB_DIM = None
_KB_META = []
_KB_VECS = None
_KB_VECS_NORM = None
_FAISS = None
_KB_FILES_META_PATH = os.path.join(_KB_DIR, 'files.json')
_KB_FILES = []
_KB_REINDEX = {'running': False, 'total': 0, 'done': 0, 'last': '', 'errors': 0}
DEEPSEEK_EMBED_URL = 'https://api.deepseek.com/v1/embeddings'
_Q_EMB_CACHE = OrderedDict()
_Q_EMB_CACHE_MAX = int(os.getenv('KB_Q_CACHE_MAX', '256'))
_Q_SEARCH_CACHE = OrderedDict()
_Q_SEARCH_CACHE_MAX = int(os.getenv('KB_QS_CACHE_MAX', '256'))

def _ensure_kb_dir():
    try:
        os.makedirs(_KB_DIR, exist_ok=True)
    except Exception:
        pass

def _get_embedder():
    global _EMBED_MODEL
    if _EMBED_MODEL is not None:
        return _EMBED_MODEL
    try:
        name = os.environ.get('KB_EMBED_MODEL', '').strip().lower()
        if (not name) or (name in ('none','disable','disabled')):
            _EMBED_MODEL = None
            return None
        _EMBED_MODEL = SentenceTransformer(os.environ.get('KB_EMBED_MODEL'))
        return _EMBED_MODEL
    except Exception:
        _EMBED_MODEL = None
        return None

def _embed_remote(texts):
    if not DEEPSEEK_API_KEY:
        return None
    headers = {
        'Authorization': f'Bearer {DEEPSEEK_API_KEY}',
        'Content-Type': 'application/json',
        'Accept': 'application/json'
    }
    model = os.environ.get('KB_EMBED_REMOTE_MODEL', 'deepseek-ai/DeepSeek-V3')
    data = {
        'model': model,
        'input': texts
    }
    try:
        resp = requests.post(DEEPSEEK_EMBED_URL, headers=headers, data=json.dumps(data), timeout=20)
        if resp.status_code != 200:
            return None
        j = resp.json()
        arr = j.get('data') or []
        vecs = []
        for it in arr:
            v = it.get('embedding') or it.get('vector') or []
            vecs.append(v)
        if not vecs:
            return None
        return np.array(vecs, dtype='float32')
    except Exception:
        return None

def _embed_fallback(texts):
    dim = 512
    out = []
    for t in texts:
        v = np.zeros((dim,), dtype='float32')
        s = (t or '')
        for w in s.split():
            h = abs(hash(w)) % dim
            v[h] += 1.0
        n = np.linalg.norm(v)
        if n > 0:
            v = v / n
        out.append(v)
    return np.array(out, dtype='float32')

def _kb_save():
    _ensure_kb_dir()
    try:
        with open(_KB_META_PATH, 'w', encoding='utf-8') as f:
            json.dump(_KB_META, f, ensure_ascii=False)
    except Exception:
        pass
    try:
        if _KB_VECS is not None:
            np.save(_KB_VECS_PATH, _KB_VECS)
    except Exception:
        pass
    try:
        if faiss is not None and _FAISS is not None:
            faiss.write_index(_FAISS, _KB_FAISS_PATH)
    except Exception:
        pass
    try:
        with open(_KB_FILES_META_PATH, 'w', encoding='utf-8') as f:
            json.dump(_KB_FILES, f, ensure_ascii=False)
    except Exception:
        pass

def _kb_load():
    _ensure_kb_dir()
    global _KB_META, _KB_VECS, _KB_VECS_NORM, _FAISS, _KB_DIM
    try:
        if os.path.exists(_KB_META_PATH):
            with open(_KB_META_PATH, 'r', encoding='utf-8') as f:
                _KB_META = json.load(f) or []
    except Exception:
        _KB_META = []
    try:
        if os.path.exists(_KB_VECS_PATH):
            _KB_VECS = np.load(_KB_VECS_PATH)
            if _KB_VECS is not None and len(_KB_VECS.shape) == 2:
                _KB_DIM = int(_KB_VECS.shape[1])
                try:
                    n = np.linalg.norm(_KB_VECS, axis=1, keepdims=True)
                    n[n==0] = 1.0
                    _KB_VECS_NORM = _KB_VECS / n
                except Exception:
                    _KB_VECS_NORM = None
    except Exception:
        _KB_VECS = None
    try:
        if faiss is not None and os.path.exists(_KB_FAISS_PATH):
            _FAISS = faiss.read_index(_KB_FAISS_PATH)
            _KB_DIM = int(_FAISS.d)
    except Exception:
        _FAISS = None
    try:
        if os.path.exists(_KB_FILES_META_PATH):
            with open(_KB_FILES_META_PATH, 'r', encoding='utf-8') as f:
                _KB_FILES[:] = json.load(f) or []
    except Exception:
        _KB_FILES[:] = []

def _normalize(v):
    n = np.linalg.norm(v)
    if n == 0:
        return v
    return v / n

def _chunk_text(s, size=1000, overlap=120):
    t = s or ''
    if len(t) <= size:
        return [t]
    out = []
    i = 0
    while i < len(t):
        j = min(len(t), i + size)
        out.append(t[i:j])
        if j >= len(t):
            break
        i = max(0, j - overlap)
    return out

def _kb_upsert_text(text, meta):
    emb = _get_embedder()
    chunks = _chunk_text(text)
    if emb is not None:
        vecs = np.array(emb.encode(chunks), dtype='float32')
    else:
        vecs = _embed_remote(chunks)
        if vecs is None:
            vecs = _embed_fallback(chunks)
    dim = int(vecs.shape[1])
    global _KB_DIM, _KB_VECS, _KB_VECS_NORM, _FAISS
    with _KB_LOCK:
        if _KB_VECS is None:
            _KB_DIM = dim
            base = vecs
        else:
            if _KB_DIM is None:
                _KB_DIM = dim
            base = np.vstack((_KB_VECS, vecs)) if _KB_DIM == dim else vecs
        ids = []
        for i, c in enumerate(chunks):
            rid = str(uuid.uuid4())
            m = {
                'id': rid,
                'title': meta.get('title') or '',
                'section': meta.get('section') or '',
                'source_url': meta.get('source_url') or '',
                'type': meta.get('type') or '',
                'text': c
            }
            _KB_META.append(m)
            ids.append(rid)
        if faiss is not None:
            if _FAISS is None:
                _FAISS = faiss.IndexFlatIP(dim)
            add = vecs.copy()
            for k in range(add.shape[0]):
                add[k, :] = _normalize(add[k, :])
            _FAISS.add(add)
        _KB_VECS = base
        try:
            n_all = np.linalg.norm(_KB_VECS, axis=1, keepdims=True)
            n_all[n_all==0] = 1.0
            _KB_VECS_NORM = _KB_VECS / n_all
        except Exception:
            _KB_VECS_NORM = None
        _kb_save()
    return {'ok': True, 'count': len(chunks)}

def _kb_search(query, top_k=4, per_doc_limit=2):
    if not isinstance(query, str) or len(query.strip()) < 2:
        return []
    key = query.strip()
    if key in _Q_EMB_CACHE:
        qv = _Q_EMB_CACHE.pop(key)
        _Q_EMB_CACHE[key] = qv
    else:
        emb = _get_embedder()
        if emb is not None:
            qv = np.array(emb.encode([key]), dtype='float32')
        else:
            qv = _embed_remote([key])
            if qv is None:
                qv = _embed_fallback([key])
        _Q_EMB_CACHE[key] = qv
        if len(_Q_EMB_CACHE) > _Q_EMB_CACHE_MAX:
            try:
                _Q_EMB_CACHE.popitem(last=False)
            except Exception:
                pass
    cache_key = f"{key}|{top_k}|{per_doc_limit}"
    if cache_key in _Q_SEARCH_CACHE:
        val = _Q_SEARCH_CACHE.pop(cache_key)
        _Q_SEARCH_CACHE[cache_key] = val
        return val
    if faiss is not None and _FAISS is not None:
        for k in range(qv.shape[0]):
            qv[k, :] = _normalize(qv[k, :])
        pool_k = max(top_k * 2, top_k)
        D, I = _FAISS.search(qv, pool_k)
        idxs = I[0].tolist()
        scores = D[0].tolist()
    else:
        if _KB_VECS is None:
            return []
        if _KB_VECS_NORM is None:
            try:
                n = np.linalg.norm(_KB_VECS, axis=1, keepdims=True)
                n[n==0] = 1.0
                mm = _KB_VECS / n
            except Exception:
                mm = _KB_VECS
        else:
            mm = _KB_VECS_NORM
        qn = _normalize(qv[0])
        sims = mm.dot(qn)
        order = np.argsort(-sims)[:max(top_k*2, top_k)].tolist()
        idxs = order
        scores = [float(sims[i]) for i in idxs]
    out = []
    per_doc = {}
    for i, sc in zip(idxs, scores):
        if len(out) >= top_k:
            break
        if i < 0 or i >= len(_KB_META):
            continue
        m = _KB_META[i]
        key = (m.get('title') or '').strip() or (m.get('source_url') or '').strip() or 'unknown'
        c = per_doc.get(key, 0)
        if c >= (per_doc_limit or 1):
            continue
        per_doc[key] = c + 1
        out.append({'score': float(sc), 'text': m.get('text') or '', 'title': m.get('title') or '', 'section': m.get('section') or '', 'source_url': m.get('source_url') or '', 'type': m.get('type') or ''})
    _Q_SEARCH_CACHE[cache_key] = out
    if len(_Q_SEARCH_CACHE) > _Q_SEARCH_CACHE_MAX:
        try:
            _Q_SEARCH_CACHE.popitem(last=False)
        except Exception:
            pass
    return out

def _env_proxies():
    p_http = os.environ.get('http_proxy') or os.environ.get('HTTP_PROXY')
    p_https = os.environ.get('https_proxy') or os.environ.get('HTTPS_PROXY')
    proxies = {}
    if p_http:
        proxies['http'] = p_http
    if p_https:
        proxies['https'] = p_https
    return proxies

def _post_with_retry(url, headers, data, stream=False, max_retries=2, timeout=30):
    proxies = _env_proxies()
    last_err_text = ''
    for i in range(max_retries + 1):
        try:
            resp = requests.post(url, headers=headers, data=json.dumps(data), timeout=timeout, stream=stream, proxies=proxies)
            if resp.status_code == 200:
                return resp
            try:
                last_err_text = resp.text
            except Exception:
                last_err_text = 'unknown'
        except Exception as e:
            last_err_text = str(e)
        if i < max_retries:
            try:
                time.sleep(2.0 + i)
            except Exception:
                pass
    return None, last_err_text

@app.route('/set-key', methods=['POST'])
def set_key():
    try:
        body = request.get_json(force=True) or {}
        k = (body.get('key') or '').strip()
        if not k:
            return jsonify({'ok': False, 'error': 'empty_key'}), 400
        global DEEPSEEK_API_KEY
        DEEPSEEK_API_KEY = k
        ok = _save_key_to_file(k)
        return jsonify({'ok': True, 'saved': bool(ok)})
    except Exception as e:
        return jsonify({'ok': False, 'error': 'exception', 'detail': str(e)}), 500

@app.route('/chat', methods=['POST'])
def chat():
    if not DEEPSEEK_API_KEY:
        return jsonify({'error': 'DEEPSEEK_API_KEY not set'}), 500
    data = request.get_json(force=True) or {}
    system = data.get('system') or '你是冥想语音助手，输出可包含 [pause:..] 和 [rate:..] 指令。'
    user = data.get('user') or ''
    payload = {
        'model': 'deepseek-chat',
        'stream': False,
        'messages': [
            {'role': 'system', 'content': system},
            {'role': 'user', 'content': user}
        ]
    }
    try:
        headers = {
            'Authorization': f'Bearer {DEEPSEEK_API_KEY}',
            'Content-Type': 'application/json',
            'Accept': 'application/json'
        }
        resp = _post_with_retry(DEEPSEEK_URL, headers, payload, stream=False, max_retries=2, timeout=25)
        if isinstance(resp, tuple):
            _, detail = resp
            if DEEPSEEK_STRICT:
                return jsonify({'error': 'deepseek_error', 'status': 502, 'detail': detail}), 502
            fallback = _fallback_script(user)
            return jsonify({'content': fallback, 'degraded': True, 'detail': str(detail)[:200]}), 200
        j = resp.json()
        content = j.get('choices', [{}])[0].get('message', {}).get('content', '')
        if not content:
            content = _fallback_script(user)
            return jsonify({'content': content, 'degraded': True}), 200
        return jsonify({'content': content})
    except Exception as e:
        return jsonify({'error': 'proxy_error', 'detail': str(e)}), 500

def _fallback_script(user_prompt: str) -> str:
    t = (user_prompt or '').strip()
    topic = t[:30] if t else '正念冥想'
    parts = [
        f"现在，让我们把注意力放在呼吸上。[pause:1500]",
        f"吸气，感受空气进入身体；呼气，轻轻释放。[pause:2000]",
        f"如果思绪飘走了，温柔地把它带回当下。[pause:2000]",
        f"注意身体的感觉：肩颈、胸腹、双手与双脚。[pause:2500]",
        f"在这片刻，请对自己保持接纳与不评判。[pause:2500]",
        f"让语速略慢一些。[rate:-10%] 感受安定与安全感。[pause:3000]",
        f"当准备好时，轻轻结束本次 {topic}，把觉察带回日常。[pause:2000]"
    ]
    return "\n".join(parts)

@app.route('/chat/stream', methods=['POST'])
def chat_stream():
    if not DEEPSEEK_API_KEY:
        return jsonify({'error': 'DEEPSEEK_API_KEY not set'}), 500
    data = request.get_json(force=True) or {}
    system = data.get('system') or '你是冥想语音助手，输出可包含 [pause:..] 和 [rate:..] 指令。'
    user = data.get('user') or ''
    emit_pause = bool(data.get('emit_pause', True))
    strip_tags = bool(data.get('strip_tags', True))
    payload = {
        'model': 'deepseek-chat',
        'stream': True,
        'messages': [
            {'role': 'system', 'content': system},
            {'role': 'user', 'content': user}
        ]
    }
    try:
        headers = {
            'Authorization': f'Bearer {DEEPSEEK_API_KEY}',
            'Content-Type': 'application/json',
            'Accept': 'text/event-stream'
        }
        resp = _post_with_retry(DEEPSEEK_URL, headers, payload, stream=True, max_retries=2, timeout=45)
        if isinstance(resp, tuple):
            _, detail = resp
            if DEEPSEEK_STRICT:
                return jsonify({'error': 'deepseek_error', 'status': 502, 'detail': detail}), 502
            fb_text = _fallback_script(user)
            def fb_stream():
                out = json.dumps({'type':'content','text': fb_text}, ensure_ascii=False)
                yield f'data: {out}\n\n'
                yield 'event: done\ndata: [DONE]\n\n'
            return Response(stream_with_context(fb_stream()), content_type='text/event-stream; charset=utf-8')

        def event_stream():
            import re
            buf = ''
            def to_ascii_digits(s: str) -> str:
                table = {ord('０'): '0', ord('１'): '1', ord('２'): '2', ord('３'): '3', ord('４'): '4', ord('５'): '5', ord('６'): '6', ord('７'): '7', ord('８'): '8', ord('９'): '9'}
                return s.translate(table)
            def cn_num_to_arabic(s: str) -> str:
                m = {'零':0,'一':1,'二':2,'两':2,'三':3,'四':4,'五':5,'六':6,'七':7,'八':8,'九':9,'十':10}
                s = s.replace(' ', '')
                if '十' in s:
                    parts = s.split('十')
                    tens = m.get(parts[0], 1) if parts[0] != '' else 1
                    ones = m.get(parts[1], 0) if len(parts) > 1 else 0
                    return str(tens*10+ones)
                return str(m.get(s, ''))
            pat = re.compile(r"([\[\uFF3B\u3010\(\uFF08\{\uFF5B])\s*pause\s*[:\uFF1A]\s*([0-9\uFF10-\uFF19]+(?:\.[0-9\uFF10-\uFF19]+)?|[一二两三四五六七八九十]+)\s*(ms|s|秒)?\s*([\]\uFF3D\u3011\)\uFF09\}\uFF5D])", re.IGNORECASE)
            start_pat = re.compile(r"[\[\uFF3B\u3010\(\uFF08\{\uFF5B]\s*pause\s*[:\uFF1A]", re.IGNORECASE)
            open_pat = re.compile(r"[\[\uFF3B\u3010\(\uFF08\{\uFF5B]")
            close_pat = re.compile(r"[\]\uFF3D\u3011\)\uFF09\}\uFF5D]")
            for raw_line in resp.iter_lines(decode_unicode=False):
                if not raw_line:
                    continue
                if raw_line.startswith(b'data: '):
                    payload = raw_line[6:]
                    try:
                        payload_str = payload.decode('utf-8', 'ignore')
                    except Exception:
                        payload_str = ''
                    if payload_str.strip() == '[DONE]':
                        if buf.strip():
                            out = json.dumps({'type':'content','text': buf}, ensure_ascii=False)
                            yield f'data: {out}\n\n'
                            buf = ''
                        yield 'event: done\ndata: [DONE]\n\n'
                        break
                    try:
                        j = json.loads(payload_str)
                        choices = j.get('choices') or []
                        if choices:
                            delta = choices[0].get('delta') or {}
                            content = delta.get('content')
                            if content:
                                buf += content
                                start = 0
                                for m in pat.finditer(buf):
                                    i0, i1 = m.span()
                                    pre = buf[start:i0]
                                    if pre:
                                        text_out = pre if not strip_tags else re.sub(pat, '', pre)
                                        out = json.dumps({'type':'content','text': text_out}, ensure_ascii=False)
                                        yield f'data: {out}\n\n'
                                    raw_num = m.group(2)
                                    unit = (m.group(3) or '').lower()
                                    num_str = to_ascii_digits(raw_num)
                                    if unit == '秒' and not re.match(r"^\d", num_str):
                                        num_str = cn_num_to_arabic(raw_num)
                                    try:
                                        num = float(num_str)
                                    except Exception:
                                        num = None
                                    if emit_pause and num is not None:
                                        ms = int(round(num*1000)) if unit in ('s','秒') else int(round(num))
                                        outp = json.dumps({'type':'pause','ms': ms}, ensure_ascii=False)
                                        yield f'data: {outp}\n\n'
                                    start = i1
                                buf = buf[start:]
                                hold = bool(open_pat.search(buf)) and not bool(close_pat.search(buf))
                                if buf and not start_pat.search(buf) and not hold:
                                    text_out2 = buf if not strip_tags else re.sub(pat, '', buf)
                                    out2 = json.dumps({'type':'content','text': text_out2}, ensure_ascii=False)
                                    yield f'data: {out2}\n\n'
                                    buf = ''
                    except Exception:
                        continue
        return Response(stream_with_context(event_stream()), content_type='text/event-stream; charset=utf-8')
    except Exception as e:
        return jsonify({'error': 'proxy_error', 'detail': str(e)}), 500

@app.route('/health', methods=['GET'])
def health():
    return jsonify({'ok': True, 'has_key': bool(DEEPSEEK_API_KEY)}), 200

@app.route('/proxy-check', methods=['GET'])
def proxy_check():
    headers = {
        'Authorization': f'Bearer {DEEPSEEK_API_KEY or ""}',
        'Content-Type': 'application/json',
        'Accept': 'application/json'
    }
    payload = {
        'model': 'deepseek-chat',
        'stream': False,
        'messages': [{'role':'system','content':'ping'},{'role':'user','content':'ping'}]
    }
    proxies = _env_proxies()
    info = {'proxies': proxies, 'has_key': bool(DEEPSEEK_API_KEY)}
    try:
        resp = requests.post(DEEPSEEK_URL, headers=headers, data=json.dumps(payload), timeout=5, proxies=proxies)
        info['status'] = resp.status_code
        if resp.status_code == 200:
            return jsonify({'ok': True, 'info': info}), 200
        else:
            try:
                info['detail'] = resp.text
            except Exception:
                info['detail'] = 'unknown'
            return jsonify({'ok': False, 'info': info}), 502
    except Exception as e:
        info['error'] = str(e)
        return jsonify({'ok': False, 'info': info}), 502

@app.route('/upload-bg', methods=['POST'])
def upload_bg():
    try:
        f = request.files.get('file')
        if not f:
            return jsonify({'ok': False, 'error': 'no_file'}), 400
        type_name = (request.form.get('type') or 'generic').strip()
        fn = (f.filename or '').lower()
        mt = (f.mimetype or '').lower()
        ext = os.path.splitext(fn)[1] or '.bin'
        base_public = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'public'))
        target_dir = os.path.join(base_public, 'user-bg')
        os.makedirs(target_dir, exist_ok=True)
        safe = ''.join([c for c in type_name if c.isalnum() or c in ('-','_')]) or 'generic'
        name = f"{safe}-{int(time.time()*1000)}{ext}"
        out_path = os.path.join(target_dir, name)
        f.save(out_path)
        kind = 'image'
        try:
            if ext.lower() in ('.mp4', '.webm', '.mov', '.mkv') or ('video' in mt):
                kind = 'video'
        except Exception:
            pass
        url = f"/user-bg/{name}"
        return jsonify({'ok': True, 'url': url, 'kind': kind}), 200
    except Exception as e:
        return jsonify({'ok': False, 'error': 'exception', 'detail': str(e)}), 500

@app.route('/stt', methods=['POST'])
def stt():
    f = request.files.get('audio')
    if not f:
        return jsonify({'error': 'no_audio'}), 400
    filename = (f.filename or '').lower()
    mimetype = (f.mimetype or '').lower()
    ext = os.path.splitext(filename)[1]
    if not ext:
        if 'webm' in mimetype:
            ext = '.webm'
        elif 'mp4' in mimetype or 'mpeg4' in mimetype:
            ext = '.mp4'
        elif 'wav' in mimetype:
            ext = '.wav'
        else:
            ext = '.wav'
    tmp = tempfile.NamedTemporaryFile(delete=False, suffix=ext)
    try:
        f.save(tmp.name)
        model = _get_whisper_model()
        if model is None:
            try:
                import whisper as _w
                model_name = os.environ.get('WHISPER_MODEL', 'base')
                model = _w.load_model(model_name)
            except Exception as e:
                return jsonify({'error': 'whisper_not_available', 'detail': str(e)}), 500
        input_path = tmp.name
        if ext.lower() != '.wav':
            out_wav = tempfile.NamedTemporaryFile(delete=False, suffix='.wav')
            try:
                proc = subprocess.run(['ffmpeg', '-y', '-i', input_path, '-af', 'afftdn', '-ar', '16000', '-ac', '1', out_wav.name], stdout=subprocess.PIPE, stderr=subprocess.PIPE)
                if proc.returncode != 0:
                    try:
                        os.unlink(out_wav.name)
                    except Exception:
                        pass
                    return jsonify({'error': 'ffmpeg_convert_failed', 'detail': proc.stderr.decode('utf-8', 'ignore')[:400]}), 500
                input_path = out_wav.name
            except FileNotFoundError as e:
                return jsonify({'error': 'ffmpeg_not_available', 'detail': str(e)}), 500
            except Exception as e:
                return jsonify({'error': 'ffmpeg_error', 'detail': str(e)}), 500
        try:
            try:
                if os.path.getsize(input_path) < 2000:
                    return jsonify({'ok': True, 'text': ''}), 200
            except Exception:
                pass
            engine = os.environ.get('STT_ENGINE', 'whisper').strip().lower()
            text = ''
            if engine == 'faster-whisper':
                fastw = _get_faster_whisper_model()
                if fastw is not None:
                    segments, info = fastw.transcribe(input_path, language='zh', vad_filter=True, beam_size=5)
                try:
                    text = ''.join([s.text for s in segments])
                except Exception:
                    text = ''
            elif engine == 'funasr':
                fun = _get_funasr_model()
                if fun is not None:
                    try:
                        out = fun.generate(input=input_path)
                        if isinstance(out, list) and out:
                            t = out[0].get('text') or ''
                            text = t.strip()
                    except Exception:
                        text = ''
            if not text:
                res = model.transcribe(
                    input_path,
                    language='zh',
                    temperature=0.0,
                    beam_size=5,
                    best_of=5,
                    patience=1.0,
                    condition_on_previous_text=False,
                    compression_ratio_threshold=2.4,
                    logprob_threshold=-1.0,
                    no_speech_threshold=0.6,
                    initial_prompt='请使用中国大陆简体中文输出识别文本。'
                )
                text = (res.get('text') or '').strip()
            if text and _CC_T2S is not None:
                try:
                    text = _CC_T2S.convert(text)
                except Exception:
                    pass
            return jsonify({'ok': True, 'text': text}), 200
        except Exception as e:
            return jsonify({'error': 'stt_failed', 'detail': str(e)}), 500
    finally:
        try:
            os.unlink(tmp.name)
        except Exception:
            pass

@app.route('/kb/files', methods=['GET'])
def kb_files():
    try:
        files_out = []
        for it in _KB_FILES:
            title = (it.get('title') or '').strip()
            cnt = 0
            try:
                for m in _KB_META:
                    if (m.get('title') or '').strip() == title:
                        cnt += 1
            except Exception:
                cnt = 0
            item = dict(it)
            item['chunks'] = cnt
            item['embedded'] = bool(cnt)
            files_out.append(item)
        return jsonify({'ok': True, 'files': files_out}), 200
    except Exception as e:
        return jsonify({'ok': False, 'error': 'exception', 'detail': str(e)}), 500

@app.route('/kb/upload', methods=['POST'])
def kb_upload():
    f = request.files.get('file')
    if not f:
        return jsonify({'ok': False, 'error': 'no_file'}), 400
    name = (f.filename or '').lower()
    mt = (f.mimetype or '').lower()
    meta = {
        'title': request.form.get('title') or (f.filename or ''),
        'section': request.form.get('section') or '',
        'source_url': request.form.get('source_url') or '',
        'type': request.form.get('type') or ''
    }
    def strip_xml(s):
        try:
            return re.sub(r"<[^>]+>", " ", s)
        except Exception:
            return s
    def parse_docx(buf):
        try:
            with zipfile.ZipFile(buf) as z:
                with z.open('word/document.xml') as d:
                    raw = d.read().decode('utf-8', 'ignore')
                    return strip_xml(raw)
        except Exception:
            return ''
    def parse_pptx(buf):
        out = []
        try:
            with zipfile.ZipFile(buf) as z:
                slides = [p for p in z.namelist() if p.startswith('ppt/slides/slide') and p.endswith('.xml')]
                slides.sort()
                for p in slides:
                    with z.open(p) as d:
                        raw = d.read().decode('utf-8', 'ignore')
                        out.append(strip_xml(raw))
        except Exception:
            return ''
        return '\n'.join(out)
    def parse_xlsx(buf):
        out = []
        try:
            with zipfile.ZipFile(buf) as z:
                for p in z.namelist():
                    if p.startswith('xl/') and p.endswith('.xml'):
                        with z.open(p) as d:
                            raw = d.read().decode('utf-8', 'ignore')
                            out.append(strip_xml(raw))
        except Exception:
            return ''
        return '\n'.join(out)
    def parse_pdf_bytes(b):
        if PyPDF2 is None:
            return ''
        try:
            import io
            reader = PyPDF2.PdfReader(io.BytesIO(b))
            texts = []
            for page in reader.pages:
                try:
                    texts.append(page.extract_text() or '')
                except Exception:
                    texts.append('')
            return '\n'.join(texts)
        except Exception:
            return ''
    buf = f.read()
    text = ''
    if ('text' in mt) or name.endswith('.txt') or 'markdown' in mt or name.endswith('.md'):
        try:
            text = buf.decode('utf-8', 'ignore')
        except Exception:
            text = ''
    elif 'word' in mt or name.endswith('.docx'):
        import io
        text = parse_docx(io.BytesIO(buf))
    elif 'presentation' in mt or name.endswith('.pptx'):
        import io
        text = parse_pptx(io.BytesIO(buf))
    elif 'spreadsheet' in mt or name.endswith('.xlsx'):
        import io
        text = parse_xlsx(io.BytesIO(buf))
    elif 'pdf' in mt or name.endswith('.pdf'):
        text = parse_pdf_bytes(buf)
    else:
        return jsonify({'ok': False, 'error': 'unsupported_mime'}), 400
    if not (text or '').strip():
        return jsonify({'ok': False, 'error': 'empty_text'}), 400
    r = _kb_upsert_text(text, meta)
    if not r.get('ok'):
        return jsonify(r), 500
    try:
        base_public = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'public'))
        out_dir = os.path.join(base_public, 'user-kb-files')
        os.makedirs(out_dir, exist_ok=True)
        ext = os.path.splitext(name)[1] or ''
        safe = ''.join([c for c in (meta.get('title') or os.path.splitext(name)[0]) if c.isalnum() or c in ('-','_')]) or 'kb'
        fname = f"{safe}-{int(time.time()*1000)}{ext}"
        out_path = os.path.join(out_dir, fname)
        with open(out_path, 'wb') as wf:
            wf.write(buf)
        url = f"/user-kb-files/{fname}"
        item = {
            'id': str(uuid.uuid4()),
            'name': name,
            'title': meta.get('title') or name,
            'mime': mt,
            'size': len(buf),
            'url': url,
            'preview': (text or '')[:400],
            'embedded': bool(r.get('count') or 0),
            'chunks': int(r.get('count') or 0)
        }
        with _KB_LOCK:
            _KB_FILES.append(item)
            _kb_save()
        return jsonify({'ok': True, 'count': r.get('count') or 0, 'file': item}), 200
    except Exception:
        return jsonify({'ok': True, 'count': r.get('count') or 0}), 200

@app.route('/kb/stats', methods=['GET'])
def kb_stats():
    try:
        dim = _KB_DIM
        try:
            if dim is None and _KB_VECS is not None and len(_KB_VECS.shape)==2:
                dim = int(_KB_VECS.shape[1])
        except Exception:
            pass
        return jsonify({
            'ok': True,
            'chunk_count': len(_KB_META) if isinstance(_KB_META, list) else 0,
            'file_count': len(_KB_FILES) if isinstance(_KB_FILES, list) else 0,
            'dim': dim or 0,
            'faiss': bool(_FAISS is not None)
        }), 200
    except Exception as e:
        return jsonify({'ok': False, 'error': 'exception', 'detail': str(e)}), 500

@app.route('/kb/rag-last', methods=['GET'])
def kb_rag_last():
    return jsonify({'ok': True, **_RAG_LAST}), 200

def _compose_rag_system(base: str, hits: list):
    intro = base or '你是冥想语音助手，输出可包含 [pause:..] 和 [rate:..] 指令。'
    if not hits:
        return intro
    texts = []
    total = 0
    for h in hits:
        t = (h.get('text') or '')[:800]
        if not t:
            continue
        if total >= 2400:
            break
        texts.append(t)
        total += len(t)
    if not texts:
        return intro
    ctx = '\n\n'.join(texts)
    return intro + '\n\n' + '以下是与问题相关的参考内容：\n' + ctx + '\n请优先基于上述参考内容回答，并保持冥想的语气与节奏。'

@app.route('/chat-rag', methods=['POST'])
def chat_rag():
    if not DEEPSEEK_API_KEY:
        return jsonify({'error': 'DEEPSEEK_API_KEY not set'}), 500
    data = request.get_json(force=True) or {}
    system = data.get('system') or '你是冥想语音助手，输出可包含 [pause:..] 和 [rate:..] 指令。'
    user = data.get('user') or ''
    emit_pause = bool(data.get('emit_pause', True))
    strip_tags = bool(data.get('strip_tags', True))
    try:
        top_k = int(data['top_k']) if 'top_k' in data else 3
    except Exception:
        top_k = 3
    try:
        per_doc_limit = int(data.get('per_doc_limit') or 1)
    except Exception:
        per_doc_limit = 1
    try:
        kb_size = len(_KB_META) if isinstance(_KB_META, list) else 0
        if kb_size >= 2000:
            top_k = min(top_k, 3)
            per_doc_limit = max(1, min(per_doc_limit, 1))
    except Exception:
        pass
    hits = [] if top_k <= 0 else _kb_search(user, top_k, per_doc_limit)
    sys2 = _compose_rag_system(system, hits)
    src = [{'title': h.get('title') or '', 'section': h.get('section') or '', 'source_url': h.get('source_url') or '', 'type': h.get('type') or '', 'score': float(h.get('score') or 0.0), 'snippet': (h.get('text') or '')[:200]} for h in hits]
    try:
        _RAG_LAST.update({'rag_used': bool(src), 'time': int(time.time()), 'query': user, 'source_count': len(src), 'sources': src})
    except Exception:
        pass
    payload = {
        'model': 'deepseek-chat',
        'stream': False,
        'messages': [
            {'role': 'system', 'content': sys2},
            {'role': 'user', 'content': user}
        ]
    }
    try:
        headers = {
            'Authorization': f'Bearer {DEEPSEEK_API_KEY}',
            'Content-Type': 'application/json',
            'Accept': 'application/json'
        }
        resp = _post_with_retry(DEEPSEEK_URL, headers, payload, stream=False, max_retries=2, timeout=25)
        if isinstance(resp, tuple):
            _, detail = resp
            if DEEPSEEK_STRICT:
                return jsonify({'error': 'deepseek_error', 'status': 502, 'detail': detail, 'rag_used': bool(src), 'sources': src}), 502
            fallback = _fallback_script(user)
            return jsonify({'content': fallback, 'degraded': True, 'detail': str(detail)[:200], 'rag_used': bool(src), 'sources': src}), 200
        j = resp.json()
        content = j.get('choices', [{}])[0].get('message', {}).get('content', '')
        if not content:
            content = _fallback_script(user)
            return jsonify({'content': content, 'degraded': True, 'rag_used': bool(src), 'sources': src}), 200
        return jsonify({'content': content, 'rag_used': bool(src), 'sources': src})
    except Exception as e:
        return jsonify({'error': 'proxy_error', 'detail': str(e)}), 500

@app.route('/chat-rag/stream', methods=['POST'])
def chat_rag_stream():
    if not DEEPSEEK_API_KEY:
        return jsonify({'error': 'DEEPSEEK_API_KEY not set'}), 500
    data = request.get_json(force=True) or {}
    system = data.get('system') or '你是冥想语音助手，输出可包含 [pause:..] 和 [rate:..] 指令。'
    user = data.get('user') or ''
    emit_pause = bool(data.get('emit_pause', True))
    strip_tags = bool(data.get('strip_tags', True))
    try:
        top_k = int(data['top_k']) if 'top_k' in data else 3
    except Exception:
        top_k = 3
    try:
        per_doc_limit = int(data.get('per_doc_limit') or 1)
    except Exception:
        per_doc_limit = 1
    try:
        kb_size = len(_KB_META) if isinstance(_KB_META, list) else 0
        if kb_size >= 2000:
            top_k = min(top_k, 3)
            per_doc_limit = max(1, min(per_doc_limit, 1))
    except Exception:
        pass
    hits = [] if top_k <= 0 else _kb_search(user, top_k, per_doc_limit)
    sys2 = _compose_rag_system(system, hits)
    src = [{'title': h.get('title') or '', 'section': h.get('section') or '', 'source_url': h.get('source_url') or '', 'type': h.get('type') or '', 'score': float(h.get('score') or 0.0), 'snippet': (h.get('text') or '')[:200]} for h in hits]
    try:
        _RAG_LAST.update({'rag_used': bool(src), 'time': int(time.time()), 'query': user, 'source_count': len(src), 'sources': src})
    except Exception:
        pass
    payload = {
        'model': 'deepseek-chat',
        'stream': True,
        'messages': [
            {'role': 'system', 'content': sys2},
            {'role': 'user', 'content': user}
        ]
    }
    try:
        headers = {
            'Authorization': f'Bearer {DEEPSEEK_API_KEY}',
            'Content-Type': 'application/json',
            'Accept': 'text/event-stream'
        }
        resp = _post_with_retry(DEEPSEEK_URL, headers, payload, stream=True, max_retries=2, timeout=45)
        if isinstance(resp, tuple):
            _, detail = resp
            if DEEPSEEK_STRICT:
                return jsonify({'error': 'deepseek_error', 'status': 502, 'detail': detail, 'rag_used': bool(src), 'sources': src}), 502
            fb_text = _fallback_script(user)
            def fb_stream():
                out0 = json.dumps({'type':'sources','rag_used': bool(src), 'sources': src}, ensure_ascii=False)
                yield f'data: {out0}\n\n'
                out = json.dumps({'type':'content','text': fb_text}, ensure_ascii=False)
                yield f'data: {out}\n\n'
                yield 'event: done\ndata: [DONE]\n\n'
            return Response(stream_with_context(fb_stream()), content_type='text/event-stream; charset=utf-8')

        def event_stream():
            import re
            buf = ''
            out0 = json.dumps({'type':'sources','rag_used': bool(src), 'sources': src}, ensure_ascii=False)
            yield f'data: {out0}\n\n'
            def to_ascii_digits(s: str) -> str:
                table = {ord('０'): '0', ord('１'): '1', ord('２'): '2', ord('３'): '3', ord('４'): '4', ord('５'): '5', ord('６'): '6', ord('７'): '7', ord('８'): '8', ord('９'): '9'}
                return s.translate(table)
            def cn_num_to_arabic(s: str) -> str:
                m = {'零':0,'一':1,'二':2,'两':2,'三':3,'四':4,'五':5,'六':6,'七':7,'八':8,'九':9,'十':10}
                s = s.replace(' ', '')
                if '十' in s:
                    parts = s.split('十')
                    tens = m.get(parts[0], 1) if parts[0] != '' else 1
                    ones = m.get(parts[1], 0) if len(parts) > 1 else 0
                    return str(tens*10+ones)
                return str(m.get(s, ''))
            pat = re.compile(r"([\[\uFF3B\u3010\(\uFF08\{\uFF5B])\s*pause\s*[:\uFF1A]\s*([0-9\uFF10-\uFF19]+(?:\.[0-9\uFF10-\uFF19]+)?|[一二两三四五六七八九十]+)\s*(ms|s|秒)?\s*([\]\uFF3D\u3011\)\uFF09\}\uFF5D])", re.IGNORECASE)
            start_pat = re.compile(r"[\[\uFF3B\u3010\(\uFF08\{\uFF5B]\s*pause\s*[:\uFF1A]", re.IGNORECASE)
            open_pat = re.compile(r"[\[\uFF3B\u3010\(\uFF08\{\uFF5B]")
            close_pat = re.compile(r"[\]\uFF3D\u3011\)\uFF09\}\uFF5D]")
            for raw_line in resp.iter_lines(decode_unicode=False):
                if not raw_line:
                    continue
                if raw_line.startswith(b'data: '):
                    payload = raw_line[6:]
                    try:
                        payload_str = payload.decode('utf-8', 'ignore')
                    except Exception:
                        payload_str = ''
                    if payload_str.strip() == '[DONE]':
                        if buf.strip():
                            out = json.dumps({'type':'content','text': buf}, ensure_ascii=False)
                            yield f'data: {out}\n\n'
                            buf = ''
                        yield 'event: done\ndata: [DONE]\n\n'
                        break
                    try:
                        j = json.loads(payload_str)
                        choices = j.get('choices') or []
                        if choices:
                            delta = choices[0].get('delta') or {}
                            content = delta.get('content')
                            if content:
                                buf += content
                                start = 0
                                for m in pat.finditer(buf):
                                    i0, i1 = m.span()
                                    pre = buf[start:i0]
                                    if pre:
                                        text_out = pre if not strip_tags else re.sub(pat, '', pre)
                                        out = json.dumps({'type':'content','text': text_out}, ensure_ascii=False)
                                        yield f'data: {out}\n\n'
                                    raw_num = m.group(2)
                                    unit = (m.group(3) or '').lower()
                                    num_str = to_ascii_digits(raw_num)
                                    if unit == '秒' and not re.match(r"^\d", num_str):
                                        num_str = cn_num_to_arabic(raw_num)
                                    try:
                                        num = float(num_str)
                                    except Exception:
                                        num = None
                                    if emit_pause and num is not None:
                                        ms = int(round(num*1000)) if unit in ('s','秒') else int(round(num))
                                        outp = json.dumps({'type':'pause','ms': ms}, ensure_ascii=False)
                                        yield f'data: {outp}\n\n'
                                    start = i1
                                buf = buf[start:]
                                hold = bool(open_pat.search(buf)) and not bool(close_pat.search(buf))
                                if buf and not start_pat.search(buf) and not hold:
                                    text_out2 = buf if not strip_tags else re.sub(pat, '', buf)
                                    out2 = json.dumps({'type':'content','text': text_out2}, ensure_ascii=False)
                                    yield f'data: {out2}\n\n'
                                    buf = ''
                    except Exception:
                        continue
        return Response(stream_with_context(event_stream()), content_type='text/event-stream; charset=utf-8')
    except Exception as e:
        return jsonify({'error': 'proxy_error', 'detail': str(e)}), 500

@app.route('/kb/delete', methods=['POST','OPTIONS'])
def kb_delete():
    if request.method == 'OPTIONS':
        return jsonify({'ok': True}), 200
    try:
        body = request.get_json(silent=True) or {}
        def _norm(s):
            try:
                return unicodedata.normalize('NFKC', (s or '')).strip().casefold()
            except Exception:
                return (s or '').strip()
        fid = (request.form.get('id') or request.args.get('id') or body.get('id') or '').strip()
        req_title = (request.form.get('title') or request.args.get('title') or body.get('title') or '').strip()
        req_name = (request.form.get('name') or request.args.get('name') or body.get('name') or '').strip()
        req_url = (request.form.get('url') or request.args.get('url') or body.get('url') or '').strip()
        target = None
        if fid:
            for it in _KB_FILES:
                if it.get('id') == fid:
                    target = it
                    break
        if not target and req_title:
            for it in _KB_FILES:
                if _norm(it.get('title') or '') == _norm(req_title):
                    target = it
                    break
        if not target and req_name:
            for it in _KB_FILES:
                if _norm(it.get('name') or '') == _norm(req_name):
                    target = it
                    break
        if not target and req_url:
            for it in _KB_FILES:
                if _norm(it.get('url') or '') == _norm(req_url):
                    target = it
                    break
        if not target:
            return jsonify({'ok': False, 'error': 'not_found'}), 404
        title = (target.get('title') or req_title or (target.get('name') or req_name) or '').strip()
        try:
            url = target.get('url') or ''
            base_public = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'public'))
            path = url.startswith('/') and os.path.join(base_public, url[1:]) or ''
            if path and os.path.exists(path):
                os.remove(path)
        except Exception:
            pass
        with _KB_LOCK:
            before_files = len(_KB_FILES)
            _KB_FILES[:] = [it for it in _KB_FILES if (it.get('id') != fid) and ((it.get('title') or '').strip() != title) and ((it.get('url') or '').strip() != (target.get('url') or '').strip())]
            removed_files = before_files - len(_KB_FILES)
            before_chunks = len(_KB_META)
            _KB_META[:] = [m for m in _KB_META if (m.get('title') or '').strip() != title]
            removed_chunks = before_chunks - len(_KB_META)
        r = _rebuild_index_from_meta()
        return jsonify({'ok': True, 'result': r, 'removed_files': removed_files, 'removed_chunks': removed_chunks}), 200
    except Exception as e:
        return jsonify({'ok': False, 'error': 'exception', 'detail': str(e)}), 500

@app.route('/kb/clear', methods=['POST','OPTIONS'])
def kb_clear():
    if request.method == 'OPTIONS':
        return jsonify({'ok': True}), 200
    try:
        removed_files = 0
        removed_chunks = 0
        removed_physical = 0
        try:
            base_public = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'public'))
            for it in list(_KB_FILES):
                url = it.get('url') or ''
                path = url.startswith('/') and os.path.join(base_public, url[1:]) or ''
                if path and os.path.exists(path):
                    try:
                        os.remove(path)
                        removed_physical += 1
                    except Exception:
                        pass
        except Exception:
            pass
        with _KB_LOCK:
            removed_files = len(_KB_FILES)
            removed_chunks = len(_KB_META)
            _KB_FILES[:] = []
            _KB_META[:] = []
        global _KB_VECS, _FAISS, _KB_DIM
        _KB_VECS = None
        _FAISS = None
        _KB_DIM = None
        _kb_save()
        return jsonify({'ok': True, 'removed_files': removed_files, 'removed_chunks': removed_chunks, 'removed_physical': removed_physical}), 200
    except Exception as e:
        return jsonify({'ok': False, 'error': 'exception', 'detail': str(e)}), 500

def _rebuild_index_from_meta():
    global _KB_VECS, _FAISS, _KB_DIM
    texts = [m.get('text') or '' for m in _KB_META]
    if not texts:
        _KB_VECS = None
        _FAISS = None
        _KB_DIM = None
        _kb_save()
        return {'ok': True, 'count': 0}
    emb = _get_embedder()
    if emb is not None:
        vecs = np.array(emb.encode(texts), dtype='float32')
    else:
        vecs = _embed_remote(texts)
        if vecs is None:
            vecs = _embed_fallback(texts)
    _KB_VECS = vecs
    _KB_DIM = int(vecs.shape[1]) if len(vecs.shape)==2 else None
    if faiss is not None:
        try:
            _FAISS = faiss.IndexFlatIP(_KB_DIM)
            add = vecs.copy()
            for k in range(add.shape[0]):
                add[k, :] = _normalize(add[k, :])
            _FAISS.add(add)
        except Exception:
            _FAISS = None
    _kb_save()
    return {'ok': True, 'count': len(texts)}

@app.route('/mcp/tools', methods=['GET'])
def mcp_tools():
    try:
        tools = [
            {'name':'mcp.get_user_profile'},
            {'name':'mcp.update_user_profile'},
            {'name':'mcp.get_today_recommendation'},
            {'name':'mcp.generate_content_for_card'},
            {'name':'mcp.log_session_metrics'},
            {'name':'mcp.get_dynamic_difficulty'}
        ]
        return jsonify({'ok': True, 'tools': tools}), 200
    except Exception as e:
        return jsonify({'ok': False, 'error': 'exception', 'detail': str(e)}), 500

@app.route('/mcp/call', methods=['POST'])
def mcp_call():
    try:
        body = request.get_json(force=True) or {}
        method = (body.get('method') or '').strip()
        params = body.get('params') or {}
        if method == 'mcp.get_user_profile':
            return jsonify({'ok': True, 'result': {}}), 200
        if method == 'mcp.update_user_profile':
            return jsonify({'ok': True}), 200
        if method == 'mcp.get_today_recommendation':
            recs = [
                {'cardId':'breathing-space','title':'呼吸空间','desc':'短时重置','reason':'演示','difficulty':3,'minutes':5,'prompt':'生成呼吸空间脚本，目标 5 分钟，使用 [pause]/[rate] 控节'},
                {'cardId':'body-scan','title':'身体扫描','desc':'释放紧张','reason':'演示','difficulty':3,'minutes':10,'prompt':'生成身体扫描脚本，目标 10 分钟，使用 [pause]/[rate] 控节'},
            ]
            return jsonify({'ok': True, 'result': {'recommendations': recs}}), 200
        if method == 'mcp.generate_content_for_card':
            return jsonify({'ok': True, 'content': '示例脚本 [pause:2s] [rate:-10%]'}), 200
        if method == 'mcp.log_session_metrics':
            return jsonify({'ok': True}), 200
        if method == 'mcp.get_dynamic_difficulty':
            return jsonify({'ok': True, 'result': {'difficulty': 3, 'rate': '+0%', 'pause': '2.0s'}}), 200
        return jsonify({'ok': False, 'error': 'unknown_method'}), 400
    except Exception as e:
        return jsonify({'ok': False, 'error': 'exception', 'detail': str(e)}), 500

@app.route('/mcp/debug/status', methods=['GET'])
def mcp_debug_status():
    try:
        return jsonify({'ok': True, 'has_key': bool(DEEPSEEK_API_KEY)}), 200
    except Exception as e:
        return jsonify({'ok': False, 'error': 'exception', 'detail': str(e)}), 500

if __name__ == '__main__':
    _kb_load()
    app.run(host='0.0.0.0', port=8009)
