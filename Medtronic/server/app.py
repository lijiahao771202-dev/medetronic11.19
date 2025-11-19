"""
/**
 * @description TTS WebSocket 服务（edge-tts，端口 8008）
 * @context 接收文本或 SSML，合成语音并通过 WebSocket 流式发送音频数据；与前端的 guidedTTS/Agent 页面配合
 */
"""

import asyncio
import websockets
import edge_tts
import json
import re
import xml.etree.ElementTree as ET

def parse_ssml(ssml_text: str, default_voice: str):
    """
    /**
     * @description 简易 SSML 解析（用于必要时的回退），支持 speak/voice/prosody/break
     */
    """
    segments = []
    try:
        root = ET.fromstring(ssml_text)
    except Exception:
        return None

    def tag_name(node):
        t = node.tag
        return t.split('}')[-1].lower() if '}' in t else t.lower()

    current_voice = default_voice

    def walk(node, params):
        nonlocal current_voice
        name = tag_name(node)
        if name == 'voice':
            v = node.attrib.get('name') or node.attrib.get('voice')
            if v:
                current_voice = v
            if node.text and node.text.strip():
                segments.append({"text": node.text.strip(), "voice": current_voice, **params})
            for child in node:
                walk(child, params)
            if node.tail and node.tail.strip():
                segments.append({"text": node.tail.strip(), "voice": current_voice, **params})
            return
        if name == 'prosody':
            new_params = dict(params)
            for k in ('rate', 'pitch', 'volume'):
                if k in node.attrib:
                    new_params[k] = node.attrib[k]
            if node.text and node.text.strip():
                segments.append({"text": node.text.strip(), "voice": current_voice, **new_params})
            for child in node:
                walk(child, new_params)
            if node.tail and node.tail.strip():
                segments.append({"text": node.tail.strip(), "voice": current_voice, **params})
            return
        if name == 'break':
            t = node.attrib.get('time', '').strip()
            segments.append({"break": t})
            if node.tail and node.tail.strip():
                segments.append({"text": node.tail.strip(), "voice": current_voice, **params})
            return
        if node.text and node.text.strip():
            segments.append({"text": node.text.strip(), "voice": current_voice, **params})
        for child in node:
            walk(child, params)
        if node.tail and node.tail.strip():
            segments.append({"text": node.tail.strip(), "voice": current_voice, **params})

    walk(root, {})
    return segments

async def tts_handler(websocket):
    async for message in websocket:
        try:
            data = json.loads(message)
            text = data.get("text")
            voice = data.get("voice", "zh-CN-XiaoxiaoNeural")
            is_ssml = bool(data.get("ssml")) or (
                isinstance(text, str) and 
                ('<' in text and '>' in text) and 
                re.search(r"<(speak|voice|prosody|break)\b", text)
            )
            rate = data.get("rate")
            pitch = data.get("pitch")
            volume = data.get("volume")
            if not text:
                continue
            if is_ssml:
                try:
                    communicate = edge_tts.Communicate(text, voice)
                    async for chunk in communicate.stream():
                        if chunk["type"] == "audio":
                            await websocket.send(chunk["data"])
                        elif chunk["type"] == "end":
                            pass
                except Exception as e:
                    stripped = re.sub(r"<[^>]+>", " ", text)
                    try:
                        communicate = edge_tts.Communicate(stripped, voice)
                        async for chunk in communicate.stream():
                            if chunk["type"] == "audio":
                                await websocket.send(chunk["data"])
                            elif chunk["type"] == "end":
                                pass
                    except Exception:
                        pass
                try:
                    await websocket.close()
                except Exception:
                    pass
            else:
                rate_arg = str(rate) if rate is not None else None
                pitch_arg = str(pitch) if pitch is not None else None
                volume_arg = str(volume) if volume is not None else None
                kwargs = {}
                if rate_arg is not None:
                    kwargs["rate"] = rate_arg
                if pitch_arg is not None:
                    kwargs["pitch"] = pitch_arg
                if volume_arg is not None:
                    kwargs["volume"] = volume_arg
                try:
                    communicate = edge_tts.Communicate(text, voice, **kwargs)
                    async for chunk in communicate.stream():
                        if chunk["type"] == "audio":
                            await websocket.send(chunk["data"])
                        elif chunk["type"] == "end":
                            pass
                except Exception:
                    pass
                try:
                    await websocket.close()
                except Exception:
                    pass
        except Exception:
            try:
                await websocket.close()
            except Exception:
                pass

async def main():
    async with websockets.serve(tts_handler, "0.0.0.0", 8008):
        await asyncio.Future()  # run forever

if __name__ == "__main__":
    asyncio.run(main())