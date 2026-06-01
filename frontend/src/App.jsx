import React, { useRef, useEffect, useState, useCallback } from 'react';
import Webcam from 'react-webcam';
import Delaunator from 'delaunator';
import './index.css';

const EMOTION_COLORS = {
    FELIZ:    [0,   220, 255],
    TRISTE:   [220,  80,  30],
    MOLESTO:  [40,   40, 255],
    SORPRESA: [0,   255, 150],
    MIEDO:    [180,  40, 255],
    ASCO:     [0,   180,  80],
    NEUTRAL:  [140, 190, 255],
};

const EMOTION_EMOJI = {
    FELIZ: '😄', TRISTE: '😢', MOLESTO: '😠',
    SORPRESA: '😲', MIEDO: '😨', ASCO: '🤢', NEUTRAL: '😐',
};

function lerp(a, b, t) { return a + (b - a) * t; }
function lerpColor(cur, tgt, t = 0.12) {
    return [lerp(cur[0], tgt[0], t), lerp(cur[1], tgt[1], t), lerp(cur[2], tgt[2], t)];
}

const KEY_LANDMARKS = new Set([33,133,362,263,61,291,0,17,94,4,1,107,336,159,386,145,374,13,14,152,10]);

export default function App() {
    const webcamRef   = useRef(null);
    const canvasRef   = useRef(null);
    const wsRef       = useRef(null);
    const colorRef    = useRef([...EMOTION_COLORS.NEUTRAL]);
    const fpsRef      = useRef([]);
    const lastTRef    = useRef(Date.now());
    const sendingRef  = useRef(false);

    const [emotion, setEmotion]     = useState('NEUTRAL');
    const [confidence, setConf]     = useState(0);
    const [fps, setFps]             = useState(0);
    const [connected, setConnected] = useState(false);

    // ── Draw Delaunay mesh on canvas ───────────────────────────────────────────
    const drawMesh = useCallback((normalized, emo) => {
        const canvas = canvasRef.current;
        const video  = webcamRef.current?.video;
        if (!canvas || !video || !normalized?.length) return;

        // Size canvas to the ACTUAL rendered pixel size of the <video> element
        const rect = canvas.parentElement.getBoundingClientRect();
        const W = rect.width;
        const H = rect.height;
        if (canvas.width !== W || canvas.height !== H) {
            canvas.width  = W;
            canvas.height = H;
        }

        const ctx = canvas.getContext('2d');
        ctx.clearRect(0, 0, W, H);

        // Map normalized [0-1] → canvas pixels.
        // react-webcam mirrored=true ALREADY mirrors the screenshot it sends,
        // so MediaPipe coords are in the mirrored frame → map X directly.
        // For Y: video is displayed with object-fit:cover inside a 16:9 box,
        // so we need to account for any vertical crop offset.
        const natW = video.videoWidth  || 796;
        const natH = video.videoHeight || 597;
        const scaleByW = W / natW;          // scale that fills width
        const scaleByH = H / natH;          // scale that fills height
        const scale    = Math.max(scaleByW, scaleByH);  // cover uses the larger
        const drawW    = natW * scale;
        const drawH    = natH * scale;
        const offX     = (W - drawW) / 2;   // horizontal crop offset (usually 0)
        const offY     = (H - drawH) / 2;   // vertical crop offset (top padding)

        const px = n => [
            offX + n[0] * drawW,  // X: no extra mirror (already mirrored by webcam)
            offY + n[1] * drawH,  // Y: shifted by crop offset
        ];

        const tgt = EMOTION_COLORS[emo] || EMOTION_COLORS.NEUTRAL;
        colorRef.current = lerpColor(colorRef.current, tgt, 0.15);
        const [r, g, b] = colorRef.current.map(Math.round);
        const color  = `rgb(${r},${g},${b})`;
        const fill   = `rgba(${Math.round(r*.3)},${Math.round(g*.3)},${Math.round(b*.3)},0.18)`;
        const bright = `rgb(${Math.min(r+90,255)},${Math.min(g+90,255)},${Math.min(b+90,255)})`;

        // Build pixel points array
        const pts = normalized.map(px);

        // Delaunay triangulation
        const flat = [];
        pts.forEach(p => { flat.push(p[0]); flat.push(p[1]); });
        const { triangles } = new Delaunator(flat);

        // Fill triangles
        ctx.fillStyle   = fill;
        ctx.strokeStyle = color;
        ctx.lineWidth   = 0.8;
        ctx.beginPath();
        for (let i = 0; i < triangles.length; i += 3) {
            const a = pts[triangles[i]];
            const b = pts[triangles[i+1]];
            const c = pts[triangles[i+2]];
            ctx.moveTo(a[0], a[1]);
            ctx.lineTo(b[0], b[1]);
            ctx.lineTo(c[0], c[1]);
            ctx.closePath();
        }
        ctx.fill();
        ctx.stroke();

        // Landmark dots
        pts.forEach((p, idx) => {
            ctx.beginPath();
            if (KEY_LANDMARKS.has(idx)) {
                ctx.arc(p[0], p[1], 4, 0, 2 * Math.PI);
                ctx.fillStyle = bright;
            } else {
                ctx.arc(p[0], p[1], 1.5, 0, 2 * Math.PI);
                ctx.fillStyle = color;
            }
            ctx.fill();
        });
    }, []);

    // ── WebSocket loop ─────────────────────────────────────────────────────────
    useEffect(() => {
        const ws = new WebSocket('ws://127.0.0.1:8000/ws/stream');
        wsRef.current = ws;

        ws.onopen  = () => { setConnected(true); scheduleFrame(); };
        ws.onclose = () => setConnected(false);
        ws.onerror = () => setConnected(false);

        ws.onmessage = (ev) => {
            const data = JSON.parse(ev.data);
            if (data.error) { scheduleFrame(); return; }

            setEmotion(data.emotion);
            setConf(data.confidence);

            if (data.landmarks?.length) drawMesh(data.landmarks, data.emotion);

            // FPS
            const now = Date.now();
            fpsRef.current.push(1000 / Math.max(now - lastTRef.current, 1));
            if (fpsRef.current.length > 30) fpsRef.current.shift();
            setFps(Math.round(fpsRef.current.reduce((a,b)=>a+b,0)/fpsRef.current.length));
            lastTRef.current = now;

            scheduleFrame();
        };

        function scheduleFrame() {
            if (!sendingRef.current) {
                sendingRef.current = true;
                requestAnimationFrame(sendFrame);
            }
        }

        function sendFrame() {
            sendingRef.current = false;
            if (ws.readyState !== WebSocket.OPEN) return;
            const shot = webcamRef.current?.getScreenshot();
            if (shot) {
                ws.send(shot);
            } else {
                scheduleFrame(); // Retry next frame if webcam not ready
            }
        }

        // Kick off after webcam has time to init
        const t = setTimeout(scheduleFrame, 1200);
        return () => { clearTimeout(t); ws.close(); };
    }, [drawMesh]);

    const [r, g, b] = colorRef.current.map(Math.round);
    const glow  = `rgba(${r},${g},${b},0.5)`;
    const solid = `rgb(${r},${g},${b})`;
    const pct   = Math.round(confidence * 100);

    return (
        <div className="app">
            {/* ── Header ── */}
            <header className="topbar">
                <div className="brand">
                    <span className="brand-icon">⬡</span>
                    <span className="brand-name">Emotion<strong>AI</strong></span>
                </div>
                <div className={`badge ${connected ? 'online' : 'offline'}`}>
                    <span className="dot" />
                    {connected ? 'En línea' : 'Sin conexión'}
                </div>
            </header>

            {/* ── Main ── */}
            <main className="layout">

                {/* Video panel */}
                <div className="video-panel" style={{ '--glow': glow, '--accent': solid }}>
                    <div className="video-frame">
                        <Webcam
                            ref={webcamRef}
                            audio={false}
                            screenshotFormat="image/jpeg"
                            mirrored={true}
                            videoConstraints={{ facingMode: 'user', width: 1280, height: 720 }}
                            className="webcam"
                        />
                        <canvas ref={canvasRef} className="overlay-canvas" />

                        {/* Corner decorations */}
                        <span className="corner tl" />
                        <span className="corner tr" />
                        <span className="corner bl" />
                        <span className="corner br" />

                        <div className="fps-badge">
                            <svg width="10" height="10" viewBox="0 0 10 10">
                                <polygon points="5,0 10,10 0,10" fill="currentColor"/>
                            </svg>
                            {fps} FPS
                        </div>
                    </div>
                </div>

                {/* Info panel */}
                <div className="info-panel">
                    {/* Emotion card */}
                    <div className="emotion-card" style={{ '--glow': glow, '--accent': solid }}>
                        <p className="label">Emoción Detectada</p>
                        <div className="emoji">{EMOTION_EMOJI[emotion]}</div>
                        <div className="emo-name" style={{ color: solid }}>{emotion}</div>

                        {/* Confidence bar */}
                        <div className="conf-track">
                            <div className="conf-fill" style={{
                                width: `${pct}%`,
                                background: `linear-gradient(90deg, rgba(${r},${g},${b},0.6), ${solid})`,
                                boxShadow: `0 0 12px ${solid}`
                            }} />
                        </div>
                        <span className="conf-pct" style={{ color: solid }}>{pct}%</span>
                    </div>

                    {/* Legend */}
                    <div className="legend">
                        {Object.entries(EMOTION_COLORS).map(([emo, [er,eg,eb]]) => (
                            <div key={emo} className={`leg-item ${emo === emotion ? 'active' : ''}`}
                                 style={{ '--lc': `rgb(${er},${eg},${eb})` }}>
                                <span className="leg-dot" />
                                <span>{EMOTION_EMOJI[emo]} {emo}</span>
                            </div>
                        ))}
                    </div>
                </div>
            </main>
        </div>
    );
}
