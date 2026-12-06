// Bespoke Interactive Labs for CMU 10-414/714 DLSys (Fall 2026)
(function () {
  const REGISTRY = {
    'dlsys-stride-lab'(el) {
      el.innerHTML = `
        <div class="w-header">
          <div class="w-title">交互实验室 · Needle NDArray Stride / Offset 零拷贝视图计算器</div>
          <span class="w-badge" data-badge></span>
        </div>
        <div class="w-controls">
          <label class="w-field"><span class="w-field-row"><span>原始 Shape (R×C)</span><span class="w-val" data-vs>4×6</span></span><input type="range" min="2" max="8" step="1" value="4" data-r /></label>
          <label class="w-field"><span class="w-field-row"><span>视图操作</span><span class="w-val" data-vo>transpose(1,0)</span></span><select data-op style="padding:0.35rem;border-radius:6px;border:1px solid var(--border);background:var(--bg);color:var(--text);"><option value="orig">原始行主序 (Compact)</option><option value="trans" selected>transpose(1, 0) 转置视图</option><option value="slice">切片 [1:, ::2] 跨步视图</option><option value="bcast">broadcast_to(4, 6) 步长 0 广播</option></select></label>
        </div>
        <div class="w-kpis" data-kpis></div>
      `;
      const rEl = el.querySelector('[data-r]'), opEl = el.querySelector('[data-op]');
      const vs = el.querySelector('[data-vs]'), vo = el.querySelector('[data-vo]');
      const badge = el.querySelector('[data-badge]'), kpis = el.querySelector('[data-kpis]');
      function draw() {
        const R = +rEl.value, C = 6, op = opEl.value;
        vs.textContent = `${R}×${C}`;
        let shape = [R, C], strides = [C, 1], offset = 0, compact = true, label = '原始 Compact';
        if (op === 'trans') { shape = [C, R]; strides = [1, C]; offset = 0; compact = false; label = 'transpose(1, 0)'; }
        else if (op === 'slice') { shape = [R - 1, Math.ceil(C / 2)]; strides = [C, 2]; offset = C; compact = false; label = 'slice [1:, ::2]'; }
        else if (op === 'bcast') { shape = [R, C]; strides = [0, 1]; offset = 0; compact = false; label = 'broadcast_to'; }
        vo.textContent = label;
        const addr11 = offset + 1 * strides[0] + 1 * strides[1];
        badge.textContent = compact ? 'is_compact() = True (零拷贝直算)' : 'is_compact() = False (需 compact() 重排或按 Stride 寻址)';
        kpis.innerHTML = `
          <div class="w-kpi"><div class="w-kpi-label">新 Shape</div><div class="w-kpi-val">(${shape.join(', ')})</div></div>
          <div class="w-kpi"><div class="w-kpi-label">新 Strides</div><div class="w-kpi-val" style="color:var(--primary)">(${strides.join(', ')})</div></div>
          <div class="w-kpi"><div class="w-kpi-label">Offset 偏移</div><div class="w-kpi-val">${offset}</div></div>
          <div class="w-kpi"><div class="w-kpi-label">元素 [1, 1] 物理索引</div><div class="w-kpi-val">${addr11}</div></div>
        `;
      }
      rEl.addEventListener('input', draw); opEl.addEventListener('change', draw);
      draw();
    },

    'dlsys-autograd-sim'(el) {
      el.innerHTML = `
        <div class="w-header">
          <div class="w-title">交互实验室 · 反向模式自动微分（Reverse-Mode AD）Adjoint 梯度追踪</div>
          <span class="w-badge" data-badge></span>
        </div>
        <div class="w-controls">
          <label class="w-field"><span class="w-field-row"><span>输入 x₁</span><span class="w-val" data-vx1>2.0</span></span><input type="range" min="-3" max="5" step="0.5" value="2" data-x1 /></label>
          <label class="w-field"><span class="w-field-row"><span>输入 x₂</span><span class="w-val" data-vx2>3.0</span></span><input type="range" min="-3" max="5" step="0.5" value="3" data-x2 /></label>
        </div>
        <div style="font-size:0.82rem;color:var(--text-muted);margin:0.4rem 0;">计算图：$v_1=x_1,\; v_2=x_2,\; v_3=v_1\cdot v_2,\; v_4=\ln(v_1+4),\; y=v_3+v_4$（节点 $v_1$ 存在双分支汇聚，验证 Adjoint 累加）</div>
        <div class="w-kpis" data-kpis></div>
      `;
      const x1El = el.querySelector('[data-x1]'), x2El = el.querySelector('[data-x2]');
      const vx1 = el.querySelector('[data-vx1]'), vx2 = el.querySelector('[data-vx2]');
      const badge = el.querySelector('[data-badge]'), kpis = el.querySelector('[data-kpis]');
      function draw() {
        const x1 = +x1El.value, x2 = +x2El.value;
        vx1.textContent = x1.toFixed(1); vx2.textContent = x2.toFixed(1);
        const v3 = x1 * x2, v4 = Math.log(x1 + 4), y = v3 + v4;
        const barV1_from_v3 = x2, barV1_from_v4 = 1 / (x1 + 4);
        const barX1 = barV1_from_v3 + barV1_from_v4;
        const barX2 = x1;
        badge.textContent = `y = ${y.toFixed(3)} · 反向拓扑序 y → v4,v3 → v2,v1`;
        kpis.innerHTML = `
          <div class="w-kpi"><div class="w-kpi-label">分支 v3→v1 贡献</div><div class="w-kpi-val">${barV1_from_v3.toFixed(3)}</div></div>
          <div class="w-kpi"><div class="w-kpi-label">分支 v4→v1 贡献</div><div class="w-kpi-val">${barV1_from_v4.toFixed(3)}</div></div>
          <div class="w-kpi"><div class="w-kpi-label">总伴随梯度 ∂y/∂x₁</div><div class="w-kpi-val" style="color:var(--primary)">${barX1.toFixed(3)}</div></div>
          <div class="w-kpi"><div class="w-kpi-label">总伴随梯度 ∂y/∂x₂</div><div class="w-kpi-val">${barX2.toFixed(3)}</div></div>
        `;
      }
      [x1El, x2El].forEach(i => i.addEventListener('input', draw));
      draw();
    }
  };

  document.addEventListener('DOMContentLoaded', () => {
    document.querySelectorAll('[data-widget]').forEach(el => {
      el.classList.add('interactive-widget');
      const fn = REGISTRY[el.dataset.widget];
      if (fn) try { fn(el); } catch (e) { console.error(e); }
    });
  });
})();
