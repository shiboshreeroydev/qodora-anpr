// Qodora ANPR frontend: upload, webcam, server camera, charts (hand-rolled, no CDN).
function showResult(r) {
  const $ = id => document.getElementById(id);
  if ($('plate-display')) $('plate-display').textContent = r.formatted || r.plate || 'NO PLATE READ';
  if ($('rec-text')) $('rec-text').textContent = r.plate || '—';
  if ($('confidence')) $('confidence').textContent =
    (r.confidence === null || r.confidence === undefined) ? '—' : r.confidence + '%';
  if ($('vehicle-status')) $('vehicle-status').innerHTML = r.plate
    ? '<span class="badge ' + r.gate_decision.toLowerCase() + '">' +
      (r.gate_decision === 'ALLOWED' ? '✓ Vehicle Allowed' :
       r.gate_decision === 'DENIED' ? '⛔ Vehicle Denied' : '? Unknown Vehicle') +
      ' · ' + r.direction + '</span>' : '—';
  if ($('timestamp')) $('timestamp').textContent = r.timestamp || '—';
  if ($('gate-reason')) $('gate-reason').textContent =
    [r.gate_reason, r.duplicate ? 'Duplicate scan suppressed.' : '',
     r.ocr_error || '',
     'Method: ' + (r.method || '-') +
       (r.yolo_confidence !== null && r.yolo_confidence !== undefined
         ? ' (YOLO ' + Math.round(r.yolo_confidence * 100) + '%)' : '') +
       ' · OCR: ' + (r.ocr_engine || '-'),
     (r.method !== 'yolo' && r.yolo_error) ? 'YOLO: ' + r.yolo_error : '']
    .filter(Boolean).join('  |  ');
  if ($('barrier')) $('barrier').classList.toggle('open', r.gate_decision === 'ALLOWED' && !r.duplicate);
  if ($('annotated') && r.annotated_image) { $('annotated').src = r.annotated_image; $('annotated').style.display = 'block'; }
  if ($('crop') && r.plate_crop) { $('crop').src = r.plate_crop; $('crop').style.display = 'block'; }
  refreshStats(); refreshRecent();
}
async function postDetect(formData) {
  const res = await fetch('/api/detect', {method: 'POST', body: formData});
  const data = await res.json();
  if (!data.ok) { alert(data.error || 'Detection failed'); return null; }
  showResult(data); return data;
}
async function refreshStats() {
  const el = document.getElementById('stat-total'); if (!el) return;
  const s = await (await fetch('/api/stats')).json();
  el.textContent = s.today_total;
  document.getElementById('stat-allowed').textContent = s.allowed;
  document.getElementById('stat-denied').textContent = s.denied;
  document.getElementById('stat-unique').textContent = s.unique_vehicles;
  document.getElementById('stat-inside').textContent = s.currently_inside;
}
async function refreshRecent() {
  const body = document.getElementById('recent-body'); if (!body) return;
  const data = await (await fetch('/api/detections?limit=8')).json();
  body.innerHTML = data.detections.map((d, i) =>
    '<tr><td>' + (i + 1) + '</td><td><b>' + (d.formatted || d.plate) + '</b></td><td>' +
    d.created_at + '</td><td>' + (d.confidence === null ? '—' : d.confidence + '%') +
    '</td><td><span class="badge ' + d.gate_decision.toLowerCase() + '">' + d.gate_decision +
    '</span></td><td><span class="badge ' + d.status.toLowerCase() + '">' + d.status +
    '</span></td></tr>').join('');
}
function drawDailyChart(daily) {
  const c = document.getElementById('daily-chart'); if (!c) return;
  const ctx = c.getContext('2d'), W = c.width, H = c.height;
  ctx.clearRect(0, 0, W, H);
  if (!daily.length) { ctx.fillStyle = '#8fb3d9'; ctx.fillText('No data yet', 20, 30); return; }
  const max = Math.max(...daily.map(d => d.count), 1);
  const bw = Math.min(70, (W - 60) / daily.length - 14);
  daily.forEach((d, i) => {
    const h = (H - 50) * d.count / max, x = 40 + i * ((W - 60) / daily.length), y = H - 30 - h;
    const grad = ctx.createLinearGradient(0, y, 0, H - 30);
    grad.addColorStop(0, '#22ff88'); grad.addColorStop(1, '#0891b2');
    ctx.fillStyle = grad; ctx.fillRect(x, y, bw, h);
    ctx.fillStyle = '#e8f4ff'; ctx.font = '13px Arial';
    ctx.fillText(d.count, x + bw / 2 - 4, y - 6);
    ctx.fillStyle = '#8fb3d9'; ctx.fillText(d.date.slice(5), x, H - 10);
  });
}
// Dashboard upload
document.addEventListener('DOMContentLoaded', () => {
  const input = document.getElementById('file-input');
  const drop = document.getElementById('drop');
  const detectFile = f => { const fd = new FormData(); fd.append('image', f); fd.append('source', 'upload'); postDetect(fd); };
  if (input) document.getElementById('detect-btn').onclick = () => {
    if (!input.files[0]) return alert('Choose a photo/video first (try samples/).');
    detectFile(input.files[0]);
  };
  if (drop) {
    ['dragover', 'dragleave', 'drop'].forEach(ev => drop.addEventListener(ev, e => {
      e.preventDefault(); drop.classList.toggle('over', ev === 'dragover');
      if (ev === 'drop' && e.dataTransfer.files[0]) detectFile(e.dataTransfer.files[0]);
    }));
  }
  // Browser webcam
  const video = document.getElementById('webcam');
  let autoTimer = null;
  const scanWebcam = () => {
    if (!video || !video.videoWidth) return alert('Start the webcam first.');
    const canvas = document.getElementById('snap');
    canvas.width = video.videoWidth; canvas.height = video.videoHeight;
    canvas.getContext('2d').drawImage(video, 0, 0);
    canvas.toBlob(blob => {
      const fd = new FormData(); fd.append('image', blob, 'webcam.jpg'); fd.append('source', 'webcam');
      postDetect(fd);
    }, 'image/jpeg', 0.9);
  };
  if (video) {
    document.getElementById('cam-on').onclick = async () => {
      try { video.srcObject = await navigator.mediaDevices.getUserMedia({video: true}); }
      catch (e) { alert('Webcam blocked/unavailable: ' + e.message + '\nAllow camera permission in the browser.'); }
    };
    document.getElementById('cam-scan').onclick = scanWebcam;
    const autoBtn = document.getElementById('cam-auto');
    autoBtn.onclick = () => {
      if (autoTimer) { clearInterval(autoTimer); autoTimer = null; autoBtn.textContent = '▶ Auto-scan: OFF'; }
      else { autoTimer = setInterval(scanWebcam, 5000); autoBtn.textContent = '⏸ Auto-scan: ON (5s)'; }
    };
    // Server camera / RTSP
    const status = document.getElementById('camera-status');
    document.getElementById('server-start').onclick = async () => {
      const r = await (await fetch('/api/camera/start', {method: 'POST',
        headers: {'Content-Type': 'application/json'},
        body: JSON.stringify({source: document.getElementById('camera-source').value})})).json();
      status.textContent = r.message;
      document.getElementById('server-feed').src = '/video_feed?t=' + Date.now();
    };
    document.getElementById('server-stop').onclick = async () => {
      const r = await (await fetch('/api/camera/stop', {method: 'POST'})).json();
      status.textContent = r.message;
    };
    document.getElementById('server-scan').onclick = async () => {
      const r = await (await fetch('/api/camera/snapshot', {method: 'POST'})).json();
      if (!r.ok) return alert(r.error); showResult(r);
    };
  }
});
