function safeText(v){const el=document.createElement('span');el.textContent=v;return el.innerHTML}

async function copyCode(id,btn){try{await navigator.clipboard.writeText(document.getElementById(id).firstChild.textContent.trim());btn.textContent='Copied'}catch{btn.textContent='Select text to copy'}}

    
        const rows=[['bright','16','8 / 8','2 (25.0%)','0 (0.0%)','0 (0.0%)','2.2ms / 6.9ms'],['dim','16','8 / 8','0 (0.0%)','0 (0.0%)','3 (18.8%)','1.9ms / 4.9ms'],['side','16','8 / 8','0 (0.0%)','0 (0.0%)','1 (6.2%)','1.3ms / 2.4ms'],['overall','48','24 / 24','2 (8.3%)','0 (0.0%)','4 (8.3%)','1.8ms / 4.2ms']];
        function showLight(k,b){document.querySelectorAll('.tab').forEach(x=>x.classList.remove('active'));if(b)b.classList.add('active');const l=k==='all'?rows:rows.filter(r=>r[0]===k);document.getElementById('light-body').innerHTML=l.map(r=>`<tr>${r.map((c,i)=>`<td class="mono" style="${i===3&&c.startsWith('2')?'color:var(--err)':''}">${c}</td>`).join('')}</tr>`).join('');}
        showLight('all');
        
  