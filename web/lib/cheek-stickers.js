import { CanvasTexture, SRGBColorSpace } from 'three';

// Recreate the motifs in models/shizuku/design/cheek-stickers.png once.
// Project the design through the pupil spacing onto the neutral skin.
export function cheekStickers() {
  const canvas = document.createElement('canvas');
  canvas.width = 1513;
  canvas.height = 320;
  const ctx = canvas.getContext('2d');
  // Leave room for the skin drawn up by a full laugh below the eyelids.
  ctx.translate(0, -520 + 26);
  const pearl = '#fffaff',
    petal = '#ffe3f4',
    lilac = '#ecbbff',
    violet = '#d3b5ff';
  function jewel(x, y, radius, shape = 'pearl', tilt = 0) {
    ctx.save();
    ctx.translate(x, y);
    ctx.rotate(tilt);
    ctx.scale(radius, radius);
    ctx.beginPath();
    if (shape === 'glint') {
      ctx.scale(0.88, 1.07);
      ctx.moveTo(0, -1);
      for (let i = 0; i < 4; i++) {
        ctx.bezierCurveTo(0.13, -0.31, 0.31, -0.13, 1, 0);
        ctx.rotate(Math.PI / 2);
      }
    } else if (shape === 'star') {
      const vertex = (i) => {
        const angle = (i * Math.PI) / 5,
          r = i % 2 ? 0.58 : 1;
        return [r * Math.sin(angle), -r * Math.cos(angle)];
      };
      for (let i = 0; i < 10; i++) {
        const [x, y] = vertex(i),
          [a, b] = vertex(i - 1),
          [c, d] = vertex(i + 1);
        ctx.lineTo(0.76 * x + 0.24 * a, 0.76 * y + 0.24 * b);
        ctx.quadraticCurveTo(x, y, 0.76 * x + 0.24 * c, 0.76 * y + 0.24 * d);
      }
    } else if (shape === 'arc') {
      ctx.moveTo(-1, 0.22);
      ctx.bezierCurveTo(-0.45, -0.66, 0.46, -0.66, 1, 0.22);
      ctx.quadraticCurveTo(0, -0.34, -1, 0.22);
    } else {
      ctx.scale(1, 0.93);
      ctx.arc(0, 0, 1, 0, 2 * Math.PI);
    }
    ctx.closePath();
    const orb = shape === 'pearl';
    const gradient = orb
      ? ctx.createLinearGradient(0, -1, 0, 1)
      : ctx.createRadialGradient(-0.06, -0.06, 0.06, 0, 0, 1);
    const colors = orb ? [violet, '#fff2fa', lilac, petal] : [pearl, '#fff2fa', lilac, petal];
    colors.forEach((color, i) => gradient.addColorStop(i / 3, color));
    ctx.shadowOffsetY = radius * 0.18;
    ctx.shadowBlur = 4 + radius * 0.36;
    ctx.shadowColor = '#ff9ac38c';
    ctx.fillStyle = gradient;
    ctx.fill();
    ctx.shadowColor = 'transparent';
    ctx.lineJoin = 'round';
    ctx.lineWidth = Math.min(0.19, 1.75 / radius);
    ctx.strokeStyle = '#fffaffdd';
    ctx.stroke();
    ctx.clip();
    if (orb) {
      ctx.fillStyle = '#fffaffdc';
      ctx.beginPath();
      ctx.ellipse(-0.25, -0.49, 0.31, 0.16, -0.44, 0, Math.PI * 2);
      ctx.ellipse(0.39, -0.35, 0.11, 0.1, 0, 0, Math.PI * 2);
      ctx.fill();
    }
    ctx.restore();
  }
  jewel(261, 586, 9, 'glint', -0.14);
  jewel(305, 637, 41, 'glint');
  jewel(363, 682, 17, 'star', 0.07);
  jewel(407, 642, 7);
  jewel(470, 670, 22, 'glint');
  jewel(542, 648, 18);
  jewel(521, 710, 14, 'glint');
  jewel(341, 729, 6);
  jewel(415, 750, 32, 'arc', -0.53);
  jewel(462, 770, 6);
  jewel(949, 653, 18, 'star', -0.1);
  jewel(998, 731, 19, 'glint');
  jewel(1042, 666, 17);
  jewel(1055, 774, 6);
  jewel(1113, 724, 43, 'glint');
  jewel(1111, 647, 6);
  jewel(1169, 636, 4);
  jewel(1186, 667, 31, 'arc', 0.06);
  jewel(1195, 711, 6);
  jewel(1243, 607, 31, 'glint');
  const map = new CanvasTexture(canvas);
  map.colorSpace = SRGBColorSpace;
  map.flipY = false;
  return map;
}
