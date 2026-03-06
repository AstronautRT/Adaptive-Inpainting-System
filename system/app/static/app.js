let sessionId = null;
let boxes = [];
let selected = new Set();

const $ = (id)=>document.getElementById(id);

function setStep(n){
  $("badgeStep").textContent = `Step ${n}/3`;
  $("s1").style.opacity = (n>=1?1:0.5);
  $("s2").style.opacity = (n>=2?1:0.5);
  $("s3").style.opacity = (n>=3?1:0.5);
}
setStep(1);

function setStatus(msg, type="info"){
  const el = $("status");
  el.textContent = msg;
  el.className = "mt-3 text-xs rounded-xl border px-3 py-2 " +
    (type==="ok"
      ? "border-emerald-300/30 bg-emerald-400/10 text-emerald-100"
      : type==="err"
      ? "border-rose-300/30 bg-rose-400/10 text-rose-100"
      : "border-white/10 bg-white/5 text-slate-200/80");
}

function renderBoxList(){
  const wrap = $("boxList");
  wrap.innerHTML = "";
  if(!boxes.length){
    wrap.innerHTML = `<div class="text-xs text-slate-300/70">暂无候选框（请先上传）</div>`;
    return;
  }
  for(const b of boxes){
    const id = String(b.id);
    const on = selected.has(id);

    const item = document.createElement("button");
    item.className =
      "text-left rounded-xl border px-3 py-2 transition " +
      (on ? "border-emerald-300/30 bg-emerald-400/10" : "border-white/10 bg-white/5 hover:bg-white/10");
    item.innerHTML = `
      <div class="text-xs font-mono">#${id} · ${b.label || "candidate"}</div>
      <div class="text-[11px] text-slate-300/70">(${b.x1},${b.y1}) → (${b.x2},${b.y2})</div>
    `;
    item.onclick = ()=>{
      if(on) selected.delete(id); else selected.add(id);
      renderBoxList();
      drawCanvas();
    };
    wrap.appendChild(item);
  }
}

let canvas, ctx, baseImg = new Image();

function drawCanvas(){
  if(!ctx) return;
  ctx.clearRect(0,0,224,224);
  if(baseImg.complete) ctx.drawImage(baseImg, 0,0,224,224);

  // draw boxes
  for(const b of boxes){
    const id = String(b.id);
    const on = selected.has(id);
    const x = b.x1, y = b.y1, w = b.x2 - b.x1, h = b.y2 - b.y1;

    ctx.lineWidth = on ? 3 : 2;
    ctx.strokeStyle = on ? "rgba(94,234,212,0.95)" : "rgba(40,220,40,0.70)";
    ctx.strokeRect(x+0.5, y+0.5, w, h);

    const label = `#${id}`;
    ctx.font = "11px ui-monospace, Menlo, Consolas, monospace";
    const tw = ctx.measureText(label).width + 8;
    ctx.fillStyle = on ? "rgba(94,234,212,0.25)" : "rgba(40,220,40,0.16)";
    ctx.fillRect(x, Math.max(0,y-16), tw, 14);
    ctx.fillStyle = "rgba(230,238,252,0.95)";
    ctx.fillText(label, x+4, Math.max(11,y-5));
  }
}

function hitTest(px, py){
  for(const b of boxes){
    if(px>=b.x1 && px<=b.x2 && py>=b.y1 && py<=b.y2) return b;
  }
  return null;
}

async function upload(){
  const file = $("file").files[0];
  if(!file){
    setStatus("请先选择文件。","err");
    return;
  }
  setStatus("上传中…");
  const fd = new FormData();
  fd.append("file", file);
  const res = await fetch("/api/upload", {method:"POST", body:fd});
  const data = await res.json();
  if(!res.ok){
    setStatus("上传失败：" + (data.detail || "unknown"), "err");
    return;
  }

  sessionId = data.session_id;
  boxes = data.boxes || [];
  selected = new Set();

  // load original for canvas + preview
  baseImg = new Image();
  baseImg.onload = ()=> drawCanvas();
  baseImg.src = `/api/image/${sessionId}/original?ts=${Date.now()}`;

  $("imgOriginal").src = baseImg.src;
  $("imgMask").src = "";
  $("imgResult").src = "";
  $("metrics").textContent = "指标：—";
  $("btnDownload").href = "#";

  renderBoxList();
  drawCanvas();

  setStep(2);
  setStatus(`上传成功 · session=${sessionId} · 候选框=${boxes.length}`, "ok");
}

async function makeMask(){
  if(!sessionId){
    setStatus("请先上传图片。","err");
    return;
  }
  if(selected.size===0){
    setStatus("请至少选择一个候选框。","err");
    return;
  }
  setStatus("生成掩码中…");
  const fd = new FormData();
  fd.append("session_id", sessionId);
  fd.append("selected_box_ids", JSON.stringify(Array.from(selected)));
  fd.append("expand_px", $("expandPx").value);

  const res = await fetch("/api/mask", {method:"POST", body:fd});
  const data = await res.json();
  if(!res.ok){
    setStatus("生成掩码失败：" + (data.detail || "unknown"), "err");
    return;
  }
  $("imgMask").src = `/api/image/${sessionId}/mask_vis?ts=${Date.now()}`;
  setStep(3);
  setStatus(`掩码生成成功 · mask_pixels=${data.mask_area}`, "ok");
}

async function inpaint(){
  if(!sessionId){
    setStatus("请先上传图片。","err");
    return;
  }
  setStatus("补全中…");
  const fd = new FormData();
  fd.append("session_id", sessionId);
  fd.append("engine", $("engine").value);
  fd.append("api_url", $("apiUrl").value);
  fd.append("radius", $("radius").value);

  const res = await fetch("/api/inpaint", {method:"POST", body:fd});
  const data = await res.json();
  if(!res.ok){
    setStatus("补全失败：" + (data.detail || "unknown"), "err");
    return;
  }
  $("imgResult").src = `/api/image/${sessionId}/result?ts=${Date.now()}`;
  $("btnDownload").href = `/api/download/${sessionId}?ts=${Date.now()}`;

  const m = data.metrics || {};
  $("metrics").textContent =
    `指标：PSNR_masked=${(m.PSNR_masked||0).toFixed(2)}  SSIM=${(m.SSIM_composite||0).toFixed(4)}  mask=${m.mask_pixels||0}`;

  setStatus("补全完成 ✅ 可下载结果", "ok");
}

function resetAll(){
  sessionId = null;
  boxes = [];
  selected = new Set();
  $("imgOriginal").src = "";
  $("imgMask").src = "";
  $("imgResult").src = "";
  $("metrics").textContent = "指标：—";
  $("btnDownload").href = "#";
  renderBoxList();
  ctx && ctx.clearRect(0,0,224,224);
  setStep(1);
  setStatus("等待上传…");
}

window.addEventListener("DOMContentLoaded", ()=>{
  canvas = $("canvas");
  ctx = canvas.getContext("2d");

  canvas.addEventListener("click", (ev)=>{
    if(!boxes.length) return;
    const rect = canvas.getBoundingClientRect();
    const x = Math.floor((ev.clientX - rect.left) * (canvas.width / rect.width));
    const y = Math.floor((ev.clientY - rect.top) * (canvas.height / rect.height));
    const b = hitTest(x,y);
    if(!b) return;
    const id = String(b.id);
    if(selected.has(id)) selected.delete(id); else selected.add(id);
    renderBoxList();
    drawCanvas();
  });

  $("btnUpload").onclick = upload;
  $("btnMask").onclick = makeMask;
  $("btnInpaint").onclick = inpaint;
  $("btnClear").onclick = ()=>{ selected=new Set(); renderBoxList(); drawCanvas(); };
  $("btnReset").onclick = resetAll;

  renderBoxList();
});