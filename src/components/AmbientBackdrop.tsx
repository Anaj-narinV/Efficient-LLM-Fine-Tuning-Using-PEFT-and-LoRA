import { useEffect, useRef } from 'react';

interface Particle {
  x: number;
  y: number;
  vx: number;
  vy: number;
  radius: number;
  alpha: number;
  hue: 'indigo' | 'violet' | 'sky';
}

const HUE_RGB: Record<Particle['hue'], string> = {
  indigo: '129, 140, 248',
  violet: '167, 139, 250',
  sky: '125, 211, 252',
};

export function AmbientBackdrop() {
  const canvasRef = useRef<HTMLCanvasElement | null>(null);

  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const ctx = canvas.getContext('2d');
    if (!ctx) return;

    const prefersReduced =
      typeof window !== 'undefined' &&
      window.matchMedia('(prefers-reduced-motion: reduce)').matches;

    let width = 0;
    let height = 0;
    let rafId = 0;
    let time = 0;

    const particles: Particle[] = Array.from({ length: 34 }, (_, idx) => {
      const hues: Particle['hue'][] = ['indigo', 'violet', 'sky'];
      return {
        x: Math.random(),
        y: Math.random(),
        vx: (Math.random() - 0.5) * 0.00018,
        vy: -0.00008 - Math.random() * 0.00016,
        radius: 1 + Math.random() * 1.9,
        alpha: 0.14 + Math.random() * 0.28,
        hue: hues[idx % hues.length],
      };
    });

    const resize = () => {
      const dpr = Math.min(window.devicePixelRatio || 1, 2);
      width = window.innerWidth;
      height = window.innerHeight;
      canvas.width = Math.floor(width * dpr);
      canvas.height = Math.floor(height * dpr);
      canvas.style.width = `${width}px`;
      canvas.style.height = `${height}px`;
      ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    };

    const drawWaves = (t: number) => {
      const waveConfigs = [
        { amp: 28, freq: 0.0018, speed: 0.0007, yRatio: 0.28, color: 'rgba(99, 102, 241, 0.075)' },
        { amp: 36, freq: 0.0014, speed: -0.0005, yRatio: 0.54, color: 'rgba(139, 92, 246, 0.065)' },
        { amp: 22, freq: 0.0022, speed: 0.0006, yRatio: 0.78, color: 'rgba(56, 189, 248, 0.045)' },
      ];

      for (const w of waveConfigs) {
        ctx.beginPath();
        ctx.moveTo(0, height);
        for (let x = 0; x <= width + 32; x += 32) {
          const y =
            height * w.yRatio +
            Math.sin(x * w.freq + t * w.speed) * w.amp +
            Math.cos(x * w.freq * 0.6 - t * w.speed * 0.8) * (w.amp * 0.45);
          ctx.lineTo(x, y);
        }
        ctx.lineTo(width, height);
        ctx.closePath();
        ctx.fillStyle = w.color;
        ctx.fill();

        ctx.beginPath();
        for (let x = 0; x <= width + 32; x += 32) {
          const y =
            height * w.yRatio +
            Math.sin(x * w.freq + t * w.speed) * w.amp +
            Math.cos(x * w.freq * 0.6 - t * w.speed * 0.8) * (w.amp * 0.45);
          if (x === 0) ctx.moveTo(x, y);
          else ctx.lineTo(x, y);
        }
        ctx.strokeStyle = w.color.replace(/0\.0\d+\)/, '0.16)');
        ctx.lineWidth = 1;
        ctx.stroke();
      }
    };

    const renderFrame = (t: number) => {
      ctx.clearRect(0, 0, width, height);

      drawWaves(t);

      // Subtle connecting filaments between nearby floating particles
      for (let i = 0; i < particles.length; i += 1) {
        const p = particles[i];
        const px = p.x * width;
        const py = p.y * height;

        for (let j = i + 1; j < particles.length; j += 1) {
          const q = particles[j];
          const qx = q.x * width;
          const qy = q.y * height;
          const dx = px - qx;
          const dy = py - qy;
          const distSq = dx * dx + dy * dy;
          if (distSq < 19000) {
            const linkAlpha = (1 - distSq / 19000) * 0.085;
            ctx.strokeStyle = `rgba(129, 140, 248, ${linkAlpha.toFixed(3)})`;
            ctx.lineWidth = 0.7;
            ctx.beginPath();
            ctx.moveTo(px, py);
            ctx.lineTo(qx, qy);
            ctx.stroke();
          }
        }
      }

      for (const p of particles) {
        const px = p.x * width;
        const py = p.y * height;
        const rgb = HUE_RGB[p.hue];

        const glow = ctx.createRadialGradient(px, py, 0, px, py, p.radius * 4.5);
        glow.addColorStop(0, `rgba(${rgb}, ${p.alpha})`);
        glow.addColorStop(1, `rgba(${rgb}, 0)`);
        ctx.fillStyle = glow;
        ctx.beginPath();
        ctx.arc(px, py, p.radius * 4.5, 0, Math.PI * 2);
        ctx.fill();

        ctx.fillStyle = `rgba(${rgb}, ${Math.min(0.75, p.alpha * 1.65)})`;
        ctx.beginPath();
        ctx.arc(px, py, p.radius, 0, Math.PI * 2);
        ctx.fill();
      }
    };

    const tick = () => {
      time += 16.6;
      for (const p of particles) {
        p.x += p.vx;
        p.y += p.vy;
        if (p.y < -0.04) {
          p.y = 1.04;
          p.x = Math.random();
        }
        if (p.x < -0.04) p.x = 1.04;
        if (p.x > 1.04) p.x = -0.04;
      }
      renderFrame(time);
      rafId = requestAnimationFrame(tick);
    };

    resize();
    if (prefersReduced) {
      renderFrame(0);
    } else {
      tick();
    }

    window.addEventListener('resize', resize);
    return () => {
      window.removeEventListener('resize', resize);
      if (rafId) cancelAnimationFrame(rafId);
    };
  }, []);

  return (
    <div
      aria-hidden="true"
      className="pointer-events-none fixed inset-0 overflow-hidden z-0"
    >
      {/* Slowly flowing aurora ribbons */}
      <div className="aurora-layer aurora-band-1" />
      <div className="aurora-layer aurora-band-2" />
      <div className="aurora-layer aurora-band-3" />

      {/* Subtle architectural perspective grid */}
      <div
        className="absolute inset-0 opacity-[0.04]"
        style={{
          backgroundImage:
            'linear-gradient(to right, rgba(148,163,184,0.65) 1px, transparent 1px), linear-gradient(to bottom, rgba(148,163,184,0.65) 1px, transparent 1px)',
          backgroundSize: '72px 72px',
          maskImage: 'radial-gradient(ellipse 80% 70% at 50% 35%, black 35%, transparent 100%)',
          WebkitMaskImage: 'radial-gradient(ellipse 80% 70% at 50% 35%, black 35%, transparent 100%)',
        }}
      />

      {/* Animated mesh waves + floating particle constellation */}
      <canvas ref={canvasRef} className="absolute inset-0 w-full h-full opacity-90" />

      {/* Vignette to preserve crisp foreground contrast */}
      <div
        className="absolute inset-0"
        style={{
          background:
            'radial-gradient(circle at 50% 25%, transparent 0%, rgba(5, 8, 17, 0.42) 75%, rgba(4, 7, 15, 0.78) 100%)',
        }}
      />
    </div>
  );
}
