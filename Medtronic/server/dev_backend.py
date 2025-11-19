"""
/**
 * @description 开发用轻量后端（临时桩）- 提供基础接口以避免前端连接拒绝
 * @context 本文件仅用于本地演示与预览，替代真实后端：健康检查、代理检查、知识库统计、重建索引状态、RAG 最近、MCP 推荐
 * @notes 生产环境请部署真实后端服务（聊天代理、TTS、STT、KB 等）；本桩返回固定或简化数据
 */
"""

from flask import Flask, jsonify, request
from flask_cors import CORS
import time

# 创建应用
app = Flask(__name__)
try:
    # 允许跨域（前端静态预览在 8000/5173 等端口）
    CORS(app, resources={r"/*": {"origins": "*"}}, supports_credentials=False)
except Exception:
    CORS(app)


@app.after_request
def _add_cors_headers(resp):
    """
    /**
     * @description 附加 CORS 头，避免跨端口调用被拦截
     */
    """
    try:
        resp.headers['Access-Control-Allow-Origin'] = '*'
        resp.headers['Access-Control-Allow-Headers'] = 'Content-Type,Authorization'
        resp.headers['Access-Control-Allow-Methods'] = 'GET,POST,PUT,DELETE,OPTIONS'
    except Exception:
        pass
    return resp


@app.route('/health', methods=['GET'])
def health():
    """
    /**
     * @description 后端健康检查：返回可用与密钥状态（此处为演示固定值）
     */
    """
    return jsonify({'ok': True, 'has_key': False}), 200


@app.route('/proxy-check', methods=['GET'])
def proxy_check():
    """
    /**
     * @description 代理检查：演示返回不可用（未配置真实密钥）
     */
    """
    return jsonify({'ok': False, 'info': {'status': 502, 'detail': 'dev-mock', 'has_key': False}}), 200


@app.route('/kb/stats', methods=['GET'])
def kb_stats():
    """
    /**
     * @description 知识库统计：演示固定空数据
     */
    """
    return jsonify({'ok': True, 'chunk_count': 0, 'file_count': 0, 'dim': 0, 'faiss': False}), 200


@app.route('/kb/reindex/status', methods=['GET'])
def kb_reindex_status():
    """
    /**
     * @description 向量化状态：演示空闲
     */
    """
    return jsonify({'ok': True, 'status': {'running': False, 'total': 0, 'done': 0, 'last': '', 'errors': 0}}), 200


@app.route('/kb/rag-last', methods=['GET'])
def kb_rag_last():
    """
    /**
     * @description 最近一次 RAG 状态：演示空
     */
    """
    return jsonify({'ok': True, 'rag_used': False, 'time': int(time.time()), 'query': '', 'source_count': 0, 'sources': []}), 200


@app.route('/mcp/call', methods=['POST'])
def mcp_call():
    """
    /**
     * @description MCP 调用桩：返回两条演示推荐，避免前端报错
     */
    """
    try:
        body = request.get_json(silent=True) or {}
    except Exception:
        body = {}
    recs = [
        {
            'cardId': 'breathing-space',
            'title': '呼吸空间',
            'desc': '短时重置，稳定节奏',
            'reason': '演示推荐',
            'difficulty': 3,
            'minutes': 5,
            'prompt': '生成一段关于呼吸空间的冥想脚本，目标时长 5 分钟；在需要处使用 [pause:...] 与 [rate:...] 控制节奏。',
            'synthetic': True
        },
        {
            'cardId': 'body-scan',
            'title': '身体扫描',
            'desc': '释放紧张，温柔觉察',
            'reason': '演示推荐',
            'difficulty': 3,
            'minutes': 10,
            'prompt': '生成一段关于身体扫描的冥想脚本，目标时长 10 分钟；在需要处使用 [pause:...] 与 [rate:...] 控制节奏。',
            'synthetic': True
        }
    ]
    return jsonify({'ok': True, 'result': {'recommendations': recs}}), 200


if __name__ == '__main__':
    # 开发服务器监听 8009，与前端默认调用端口一致
    app.run(host='0.0.0.0', port=8009)