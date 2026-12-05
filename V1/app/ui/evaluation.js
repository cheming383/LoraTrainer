let EV_CANDIDATES=[], EV_CATALOG=[], EV_REFS=[], EV_REPORT=null, EV_BUSY=false, EV_DETAIL=null;
const evEl=id=>document.getElementById(id), evVal=id=>evEl(id).value.trim();
function evalReset(){
    EV_CANDIDATES=[]; EV_CATALOG=[]; EV_REFS=[]; EV_REPORT=null; EV_DETAIL=null;
    for(const id of ['ev_candidates','ev_refs','ev_runs','ev_report']) evEl(id).innerHTML='';
    for(const id of ['ev_refpaths','ev_manual','ev_other_dataset']) evEl(id).value='';
    evEl('ev_catalog_status').textContent='正在读取当前工作集的训练产物…';
    evEl('ev_message').textContent='';
    evEl('ev_dialog').close();
}
function evalMode(){
    const generate=evVal('ev_mode')==='generate';
    evEl('ev_generation').style.display=generate?'block':'none';
    evEl('ev_catalog').hidden=!generate;
    evalRenderCandidates();
}
async function evalInit(){
    const epoch=VIEW_EPOCH;
    try{
        const r=await api('/api/evaluation/catalog');
        if(epoch!==VIEW_EPOCH)return;
        if(r.error)throw Error(r.error);
        const previous=new Map(EV_CATALOG.map(c=>[c.path,c]));
        const trigger=DS.find(dataset=>dataset.root===WORKDIR)?.trigger||'mychar';
        EV_CATALOG=r.candidates.map(c=>previous.get(c.path)||{...c,trigger,strength:0.9,selected:false});
        evEl('ev_catalog_status').textContent='当前工作集找到 '+EV_CATALOG.length+' 个训练产物。';
        if(!evVal('ev_prompts'))evEl('ev_prompts').value=r.prompts.join('\n');
        evEl('ev_resources').textContent=Object.entries(r.resources).map(([k,v])=>k+'：'+(v.exists?'文件存在（不代表环境已就绪）':'缺少')+' '+v.path).join('；');
        evalMode();
        await evalRefreshRuns();
    }catch(e){
        if(epoch===VIEW_EPOCH)evEl('ev_message').textContent=e.message;
    }
}
async function evalLoadOtherDataset(){
    const path=evVal('ev_other_dataset'),epoch=VIEW_EPOCH;
    if(!path)return;
    try{
        const r=await api('/api/evaluation/catalog?dataset='+encodeURIComponent(path));
        if(epoch!==VIEW_EPOCH)return;
        if(r.error)throw Error(r.error);
        const known=new Set(evalCandidates('generate').map(c=>c.path));
        const candidates=r.candidates.filter(c=>!known.has(c.path));
        for(const c of candidates) EV_CANDIDATES.push({...c,label:r.dataset+'/'+c.label,trigger:'mychar',
                                                        strength:0.9,mode:'generate',selected:false});
        evalRenderCandidates();
        evEl('ev_message').textContent='已加载 '+candidates.length+' 个其他工作集候选，请勾选。';
    }catch(e){
        if(epoch===VIEW_EPOCH)evEl('ev_message').textContent=e.message;
    }
}
function evalCandidates(mode=evVal('ev_mode')){
    const manual=EV_CANDIDATES.filter(c=>c.mode===mode);
    return mode==='generate'?[...EV_CATALOG,...manual]:manual;
}
function evalAddManual(){
    const path=evVal('ev_manual');
    if(!path)return;
    EV_CANDIDATES.push({path,label:path.split(/[\\/]/).pop(),trigger:'mychar',strength:0.9,mode:evVal('ev_mode'),selected:true});
    evEl('ev_manual').value='';
    evalRenderCandidates();
}
function evalRenderCandidates(){
    const candidates=evalCandidates(), generate=evVal('ev_mode')==='generate';
    evEl('ev_candidates').innerHTML=candidates.map((c,i)=>{
        const fields=generate
            ? '<td><input data-field="trigger" value="'+esc(c.trigger)+'" size="9"></td><td><input data-field="strength" type="number" step="0.05" value="'+c.strength+'" style="width:75px"></td>'
            : '<td>—</td><td>—</td>';
        const remove=c.mode?'<button class="ghost" data-remove>移除</button>':'';
        return '<tr data-ev-row="'+i+'"><td><input type="checkbox" data-evcandidate aria-label="加入 '+esc(c.label)+'"'+(c.selected?' checked':'')+'></td>'
            +'<td><input data-field="label" value="'+esc(c.label)+'"><div class="muted">'+esc(c.path)+'</div></td>'
            +fields+'<td>'+remove+'</td></tr>';
    }).join('');
    evEl('ev_candidates').querySelectorAll('tr').forEach(row=>{
        const c=candidates[Number(row.dataset.evRow)];
        row.querySelector('[data-evcandidate]').addEventListener('change',e=>{c.selected=e.target.checked;});
        for(const x of row.querySelectorAll('[data-field]')) x.addEventListener('input',()=>{
            c[x.dataset.field]=x.dataset.field==='strength'?Number(x.value):x.value;
        });
        row.querySelector('[data-remove]')?.addEventListener('click',()=>{
            EV_CANDIDATES.splice(EV_CANDIDATES.indexOf(c),1);
            evalRenderCandidates();
        });
    });
}
async function evalLoadRefs(){const epoch=VIEW_EPOCH;const r=await api('/api/evaluation/images','POST',{paths:evVal('ev_refpaths').split('\n').map(s=>s.trim()).filter(Boolean)});if(epoch!==VIEW_EPOCH)return;if(r.error){evEl('ev_message').textContent=r.error;return;}EV_REFS=r.images;evEl('ev_refs').innerHTML=EV_REFS.map((x,i)=>'<label style="width:120px;overflow-wrap:anywhere"><input type="checkbox" data-evref="'+i+'" checked><img loading="lazy" style="width:110px;height:110px;object-fit:contain" src="/api/img?thumb=1&f='+encodeURIComponent(x.path)+'"><br>'+esc(x.name)+'</label>').join('');evEl('ev_message').textContent='已载入 '+EV_REFS.length+' 张参考图，请勾选。';}
function evalSelectRefs(v){document.querySelectorAll('[data-evref]').forEach(x=>x.checked=v);}
async function evalStart(){if(EV_BUSY)return;const epoch=VIEW_EPOCH;EV_BUSY=true;evEl('ev_start').disabled=true;try{const references=[...document.querySelectorAll('[data-evref]:checked')].map(x=>EV_REFS[Number(x.dataset.evref)].path);
const payload={mode:evVal('ev_mode'),references,candidates:evalCandidates().filter(c=>c.selected).map(({path,label,trigger,strength})=>({path,label,trigger,strength})),prompts:evVal('ev_prompts').split('\n').filter(x=>x.trim()),seeds:evVal('ev_seeds').split(',').filter(x=>x.trim()).map(Number),metrics:['face','musiq','clipiqa'].filter(x=>evEl('ev_'+x).checked),generation:{addr:val('t_addr'),steps:Number(evVal('ev_steps')),width:Number(evVal('ev_width')),height:Number(evVal('ev_height')),unet:evVal('ev_unet'),clip:evVal('ev_clip'),vae:evVal('ev_vae'),workflow:evVal('ev_workflow')},start:true};
const r=await api('/api/evaluation/start','POST',payload);if(epoch!==VIEW_EPOCH)return;if(r.error)throw Error(r.error);evEl('ev_message').textContent='已加入比较任务，参考图 '+r.reference_count+' 张。';await evalRefreshRuns(r.id);await refreshQ();}catch(e){if(epoch===VIEW_EPOCH)evEl('ev_message').textContent=e.message;}finally{EV_BUSY=false;evEl('ev_start').disabled=false;}}
async function evalRefreshRuns(selected){const epoch=VIEW_EPOCH;const previous=selected||evVal('ev_runs');const r=await api('/api/evaluation/runs');if(epoch!==VIEW_EPOCH)return;if(r.error)return;evEl('ev_runs').innerHTML=(r.runs||[]).map(x=>'<option value="'+esc(x.id)+'">'+esc(x.id+' — '+x.status)+'</option>').join('');if([...evEl('ev_runs').options].some(x=>x.value===previous))evEl('ev_runs').value=previous;await evalLoadReport();}
function evalFile(file){return '/api/evaluation/file?id='+encodeURIComponent(EV_REPORT.id)+'&file='+encodeURIComponent(file);}
const evNum=x=>x===null||x===undefined?'—':Number(x).toFixed(4);
async function evalLoadReport(){let id=evVal('ev_runs'),epoch=VIEW_EPOCH;if(!id)return;let r=await api('/api/evaluation/report?id='+encodeURIComponent(id));if(epoch!==VIEW_EPOCH||id!==evVal('ev_runs'))return;if(r.error){evEl('ev_report').textContent=r.error;return;}if(EV_REPORT?.id!==r.id)EV_DETAIL=null;EV_REPORT=r;const opt=evEl('ev_runs').selectedOptions[0];if(opt)opt.textContent=r.id+' — '+(r.queue_status==='stopped'?'stopped':r.status);evalRenderReport();}
function evalRenderReport(){const r=EV_REPORT;let h='<p>状态：'+esc(r.status)+'；队列：'+esc(r.queue_status||'—')+'。有效参考脸：'+(r.reference_valid??'待评估')+' / '+r.references.length+'</p>';
h+='<p class="muted">每图取有效参考相似度的中位数，候选平均分取这些中位数的平均；另列同条件共同有效样本分数。无效格为 —，不当作 0。不同候选有效数量不同时，直接平均不完全可比。</p>';
h+=(r.errors||[]).map(e=>'<p style="color:#b45309">'+esc(e)+'</p>').join('');h+='<p><a target="_blank" href="'+evalFile('manifest.json')+'">完整测试配置</a> · <a target="_blank" href="'+evalFile('report.json')+'">完整评分 JSON</a></p>';
h+='<div style="overflow:auto"><table><thead><tr><th>候选</th><th>平均相似度</th><th>共同有效样本均值</th><th>有效脸/总图</th><th>最低单图</th><th>MUSIQ 均值/有效数</th><th>CLIP-IQA 均值/有效数</th><th>明细</th></tr></thead><tbody>';
r.candidates.forEach((c,i)=>{let s=c.summary||{},q=s.quality||{};h+='<tr><td>'+esc(c.label)+'<br>强度 '+esc(c.strength)+'<br><small>'+esc(c.model_sha256||'已有图片／尚未读取模型')+'</small></td><td>'+evNum(s.mean)+'</td><td>'+evNum(s.paired_mean)+' / '+(s.paired_count??0)+'</td><td>'+(s.valid??0)+'/'+(s.total??c.images.length)+'</td><td>'+evNum(s.minimum)+'</td><td>'+evNum(q.musiq?.mean)+' / '+(q.musiq?.valid??0)+'</td><td>'+evNum(q.clipiqa?.mean)+' / '+(q.clipiqa?.valid??0)+'</td><td><button onclick="evalDetails('+i+')">展开矩阵与图片</button></td></tr>';});
h+='</tbody></table></div><div id="ev_details"></div>';evEl('ev_report').innerHTML=h;if(EV_DETAIL!==null&&r.candidates[EV_DETAIL])evalDetails(EV_DETAIL);}
function evalDetails(index){EV_DETAIL=index;const c=EV_REPORT.candidates[index],refs=EV_REPORT.references;let h='<h3>'+esc(c.label)+'：'+c.images.length+' × '+refs.length+' 相似度矩阵</h3><p>点击任一格查看生成图与参考图；点击行标题可按相同提示词、种子并排比较候选。</p>';
if(c.matrix)h+='<a download href="'+evalFile(c.id+'_matrix.csv')+'">下载完整矩阵 CSV</a>';
h+='<div style="overflow:auto;max-height:620px"><table style="white-space:nowrap"><thead><tr><th>生成图 / 参考图</th>'+refs.map((x,j)=>'<th title="'+esc(x.face_error||x.source)+'">R'+(j+1)+'<br>'+esc(x.name)+(x.face_error?'<br>不可评估':'')+'</th>').join('')+'<th>本图中位数</th></tr></thead><tbody>';
c.images.forEach((im,i)=>{h+='<tr><th><button class="ghost" onclick="evalCompare('+index+','+i+')">'+esc(im.name)+'</button>'+(im.error||im.face_error?'<br><small>'+esc(im.error||im.face_error)+'</small>':'')+'</th>';refs.forEach((ref,j)=>{h+='<td><button class="ghost" onclick="evalPair('+index+','+i+','+j+')">'+evNum(c.matrix?.[i]?.[j])+'</button></td>';});h+='<td>'+evNum(c.summary?.row_scores?.[i])+'</td></tr>';});h+='</tbody></table></div>';
h+='<details><summary>按提示词统计与质量单图评分</summary><pre style="white-space:pre-wrap">'+esc(JSON.stringify(c.by_prompt||[],null,2))+'</pre><table><tr><th>图片</th><th>MUSIQ</th><th>CLIP-IQA</th><th>异常</th></tr>'+c.images.map(im=>'<tr><td>'+esc(im.name)+'</td><td>'+evNum(im.quality?.musiq)+'</td><td>'+evNum(im.quality?.clipiqa)+'</td><td>'+esc(JSON.stringify(im.quality_errors||{}))+'</td></tr>').join('')+'</table></details>';
h+='<div style="display:flex;flex-wrap:wrap;gap:12px">'+c.images.map((im,i)=>'<button class="ghost" style="width:155px" onclick="evalPair('+index+','+i+',0)">'+(im.image?'<img loading="lazy" style="width:140px;height:160px;object-fit:contain" src="'+evalFile(im.image)+'">':'生成失败')+'<br>'+esc(im.name)+'</button>').join('')+'</div>';evEl('ev_details').innerHTML=h;}
function evalPhoto(record,label){return '<div style="flex:1;min-width:220px"><b>'+esc(label)+'</b><p>'+esc(record.name||'')+'</p>'+(record.image?'<a target="_blank" href="'+evalFile(record.image)+'"><img style="width:100%;max-height:470px;object-fit:contain" src="'+evalFile(record.image)+'"></a>':'无图片')+(record.face_image?'<img style="max-width:160px;max-height:160px" src="'+evalFile(record.face_image)+'">':'')+'<p>'+esc(record.error||record.face_error||'')+'</p><small>'+esc(record.prompt||record.source||'')+'</small></div>';}
function evalPair(ci,ri,rj){const c=EV_REPORT.candidates[ci],im=c.images[ri],ref=EV_REPORT.references[rj];evEl('ev_pair').innerHTML='<p>余弦相似度：'+evNum(c.matrix?.[ri]?.[rj])+'（不是概率）</p><div style="display:flex;gap:16px;flex-wrap:wrap">'+evalPhoto(im,'生成图：'+c.label)+evalPhoto(ref,'参考图 R'+(rj+1))+'</div>';evEl('ev_dialog').showModal();}
function evalCompare(ci,ri){const im=EV_REPORT.candidates[ci].images[ri];if(!im.prompt_template){evalPair(ci,ri,0);return;}let h='<p>相同提示词模板、种子 '+im.seed+'</p><div style="display:flex;gap:12px;flex-wrap:wrap">';EV_REPORT.candidates.forEach(c=>{const match=c.images.find(x=>x.seed===im.seed&&x.prompt_template===im.prompt_template);if(match)h+=evalPhoto(match,c.label);});evEl('ev_pair').innerHTML=h+'</div>';evEl('ev_dialog').showModal();}
setInterval(()=>{if(WORKSPACE_READY&&evEl('tab-test').style.display!=='none'&&EV_REPORT&&['queued','running','scoring'].includes(EV_REPORT.status))evalLoadReport();},5000);
