'use strict';
const $=id=>document.getElementById(id), e=v=>String(v??'').replace(/[&<>"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
const routes={workspace:'工作集与分组',qc:'选片体检',crop:'截图',caption:'打标',review:'审查与写入',train:'训练',queue:'公共队列',evaluation:'结果与比较'};
let state={datasets:[],goals:[]},project=null,backends=[],route='workspace',epoch=0,selection=new Set(),review=null,qpage=1,queue=[],logid='',dirty=false;
let matrixWasTraining = false;
const msg=s=>{$('message').textContent=s||'';};
async function api(path,body){let r=await fetch(path,{method:body===undefined?'GET':'POST',headers:{'Content-Type':'application/json'},body:body===undefined?undefined:JSON.stringify(body)});let d=await r.json();if(!r.ok||d.error)throw Error(d.error||r.statusText);return d;}
function post(path,body={}){return api('/api/v2/'+path,{...body,_dataset_name:state.active});}
async function run(fn){try{msg('');await fn();}catch(err){msg(err.message);}}
function input(id,label,value,type='text'){return `<label>${e(label)}<input id="${id}" type="${type}" value="${e(value)}"></label>`;}
function options(items,value){return items.map(([v,l])=>`<option value="${e(v)}" ${v===value?'selected':''}>${e(l)}</option>`).join('');}
function groupsOptions(value,all=false){return (all?'<option value="all">全部分组</option>':'')+options(project.project.groups.map(g=>[g.id,g.name+' · '+(g.trigger||'未填触发词')]),value);}
function foldersOptions(value='all'){return '<option value="all">全部成品目录</option>'+options([...new Set(project.assets.map(a=>a.id.split('/')[0]))].map(x=>[x,x]),value);}
function thumbnail(a){return '/api/img?thumb=1&f='+encodeURIComponent(a.path)+'&v='+a.image_version;}
async function reload(){let n=++epoch;let [s,b]=await Promise.all([api('/api/v2/state'),api('/api/v2/backends')]);if(n!==epoch)return;state=s;backends=b.backends;
 $('version').textContent=s.version||'版本未知';
 $('workspace').value=s.workspace||$('workspace').value;$('dataset').innerHTML='<option value="">选择工作集</option>'+options(s.datasets.map(d=>[d.name,d.name]),s.active);
 project=s.active?await api('/api/v2/project'):null;if(n!==epoch)return;
 $('goalLabel').textContent=project?s.goals.find(g=>g.id===project.project.goal)?.name:'尚未选择';$('counts').textContent=project?`${project.assets.length} 张成品 · ${project.project.groups.length} 个分组`:'请选择工作区与工作集';
 selection.clear();review=null;dirty=false;render();}
function reviewEdited() {
    return review && [...document.querySelectorAll('[data-review]')].some(
        field => field.value !== review.rows[Number(field.dataset.review)].caption);
}

function captionDraft() {
    return $('legacy')?.contentWindow?.v2CaptionDraft?.();
}

async function confirmLeave() {
    const editedReview = reviewEdited();
    const draft = captionDraft();
    if (!dirty && !editedReview && !draft) return true;
    const dialog = $('leaveDialog');
    if (dialog.open) return false;
    $('leaveText').textContent = draft?.text || (editedReview ? '是否先写入当前审查文本？' : '是否先保存分组和图片归属？');
    dialog.returnValue = 'cancel';
    const choice = await new Promise(resolve => {
        dialog.addEventListener('close', () => resolve(dialog.returnValue), {once: true});
        dialog.showModal();
    });
    if (choice === 'cancel') return false;
    if (choice === 'save') {
        if (draft) return await draft.save();
        if (editedReview) return await exportReview();
        await saveGroups(false);
    }
    dirty = false;
    review = null;
    return true;
}

async function go(next) {
    if (next === route || !await confirmLeave()) return;
    history.pushState(null, '', '#/' + next);
    await render();
}

function queueNotice(message) {
    msg(message);
    alert(message);
}
async function render(){route=location.hash.slice(2)||'workspace';if(!routes[route])route='workspace';$('nav').innerHTML=Object.entries(routes).map(([k,l],i)=>`<a href="#/${k}" class="${route===k?'active':''}">${String(i+1).padStart(2,'0')}　${l}</a>`).join('');
 if(project&&['workspace','review','train','caption','crop'].includes(route)&&!dirty){project=await api('/api/v2/project');}
 let view=$('view');view.innerHTML=`<h1>${routes[route]}</h1>`;
 if(route==='workspace'){renderWorkspace();return;}
 if(!project&&route!=='queue'){view.innerHTML+='<p class="lede">先打开workspace，然后选择或新建工作集。</p>';return;}
 if(['qc','crop','caption'].includes(route)){renderLegacy(route);return;}
 if(route==='review'){renderReview();return;}if(route==='train'){renderTrain();return;}
 if(route==='queue'){view.innerHTML+='<p class="lede">截图、打标、翻译、训练和比较共用队列；CPU选片体检独立运行。新任务排到末尾，列表按最新在上显示。</p><div class="row toolbar"><button class="primary" data-action="start">开始队列</button><button data-action="stop">停止队列</button><button data-action="clear">清理已结束记录</button><button data-action="cleanupResume">清理当前集续训文件</button><span id="queueStatus"></span></div><div id="queueTable"></div><div class="panel"><div class="row"><h2>任务日志</h2><button data-action="log">立即刷新日志</button><span class="muted">选中后每5分钟刷新</span></div><pre id="log">点击任务的“日志”查看。</pre></div>';await refreshQueue();await loadLog(true);return;}
 if(route==='evaluation')await renderEvaluation();}
function renderWorkspace(){let view=$('view');view.innerHTML+='<p class="lede">新建名称按类型统一开头。旧 dataset* 原名保留，默认识别为人物，可在下方调整用途。</p>';
 view.innerHTML+=`<div class="panel"><h2>新建工作集</h2><div class="row"><label>训练目标<select id="newGoal">${options(state.goals.map(g=>[g.id,g.name]),'person')}</select></label>${input('newName','工作集名称',nextName('person'))}<button class="primary" data-action="create">建立并打开</button></div><p class="muted">仅建立 .project 与待截图，不复制模型。可加名称后缀，例如 actionDataset001_倒立。</p></div>`;
 if(!project)return;
 view.innerHTML+=`<div class="panel"><div class="row"><h2>训练分组</h2><button data-action="addGroup">新增分组</button><button class="primary" data-action="saveGroups">保存分组与归属</button></div><p class="muted">例如“倒立 / handstand_x”和“弓步 / lunge_x”分别一组；同一角色的全身与脸可分组并设置不同repeat。打标补充要求只控制描述，附加文本才会进入训练caption。</p><div class="row"><label>工作集用途<select id="editGoal">${options(state.goals.map(g=>[g.id,g.name]),project.project.goal)}</select></label><label>记住训练后端<select id="savedBackend"><option value="">未指定</option>${options(backends.map(b=>[b.id,b.name]),project.project.backend_id)}</select></label></div><div class="groups" id="groups">${project.project.groups.map(groupCard).join('')}</div></div>
 <div class="panel"><h2>图片归属</h2><div class="row"><label>成品目录<select id="assetFolder">${foldersOptions()}</select></label><label>目标组<select id="assignGroup">${groupsOptions()}</select></label><button data-action="selectVisible">选择当前目录全部</button><button data-action="clearSelection">清空选择</button><button data-action="assign">分配选中图片</button></div><div class="row">${input('familyName','参考族标记（同一参考图/近重复素材，可留空）','')}<button data-action="family">给选中图片设置参考族</button></div><p id="selectedCount" class="muted">已选择0张；归属修改后请保存分组。全身与脸部分别按目录选择。</p><div class="gallery" id="assets"></div></div>`;renderAssets();}
function nextName(goal){let prefix=state.goals.find(g=>g.id===goal)?.prefix||'charDataset';let i=1;while(state.datasets.some(d=>d.name.startsWith(prefix+String(i).padStart(3,'0'))))i++;return prefix+String(i).padStart(3,'0');}
function groupCard(g){return `<div class="group" data-gid="${e(g.id)}"><label>组名<input data-key="name" value="${e(g.name)}"></label><label>触发词<input data-key="trigger" value="${e(g.trigger)}" placeholder="如 handstand_x"></label><div class="row"><label>repeat<input type="number" min="1" data-key="repeat" value="${g.repeat}"></label><label>用途<select data-key="use">${options([['train','参与训练'],['holdout','留出，不参与训练']],g.use)}</select></label></div><div class="row"><label>导出语言<select data-key="lang">${options([['cn','中文'],['en','英文']],g.lang||'cn')}</select></label><label>服装绑定<select data-key="bind">${options([['on','绑定（导出省略服装字段）'],['off','不绑定（保留服装描述）']],g.bind||'off')}</select></label></div><label>打标补充要求<textarea data-key="prompt" placeholder="例如：重点描述特殊饰品的可见形状与佩戴位置">${e(g.prompt)}</textarea></label><label>训练附加文本<textarea data-key="extra" placeholder="会加在触发词后，保持全文，可留空">${e(g.extra)}</textarea></label><p class="muted">ID ${e(g.id)} · ${project.assets.filter(a=>a.group_id===g.id).length}张</p><button class="danger" data-action="deleteGroup" data-id="${e(g.id)}">删除空组</button></div>`;}
function collectGroups(){let doc=structuredClone(project.project);if($('editGoal'))doc.goal=$('editGoal').value;if($('savedBackend'))doc.backend_id=$('savedBackend').value;
 if($('groups'))doc.groups=[...document.querySelectorAll('[data-gid]')].map(el=>{let old=doc.groups.find(g=>g.id===el.dataset.gid)||{id:el.dataset.gid};let g={...old};el.querySelectorAll('[data-key]').forEach(f=>g[f.dataset.key]=f.dataset.key==='repeat'?Number(f.value):f.value);return g;});return doc;}
function renderAssets(){let folder=$('assetFolder').value;let rows=project.assets.filter(a=>folder==='all'||a.id.split('/')[0]===folder);
 $('assets').innerHTML=rows.map(a=>`<label class="image-card ${selection.has(a.id)?'selected':''}"><input type="checkbox" data-pick="${e(a.id)}" ${selection.has(a.id)?'checked':''}> ${e(a.id)}<img loading="lazy" src="${thumbnail(a)}"><span class="pill">${e(project.project.groups.find(g=>g.id===a.group_id)?.name||'未分组')}</span></label>`).join('')||'<p class="muted">没有成品。先选片复制，再在截图页生成成品。</p>';if($('selectedCount'))$('selectedCount').textContent=`已选择${selection.size}张；分配后请保存分组。`;}
async function saveGroups(refresh = true) {
    await post('project', {project: collectGroups(), token: project.token});
    dirty = false;
    if (refresh !== false) await reload();
    msg('分组和图片归属已保存。');
}
function renderLegacy(panel){let notes={qc:'沿用原选片：复制源、参考脸、模糊与相似度筛选和复制目标。非人物工作集使用整图清晰度/曝光体检；无脸不会自动剔除。',crop:'保留原来的截图审查和手动重裁。人物可自动生成全身与脸；其他用途默认整图保留，不识别人脸、不转正。',caption:'保留逐图一览、中文编辑、英文折叠与整批翻译。使用下方按组打标，组触发词和打标补充要求会固定在任务里。'};
 $('view').innerHTML+=`<p class="lede">${notes[panel]}</p>`;
 if(panel==='crop')$('view').innerHTML+=`<div class="panel row">${input('wholeStem','整图目录前缀','concept')}<button data-action="wholeCrop">整图保留加入队列</button><span class="muted">不裁脸，适合倒立、服装、饰品、风格。完成后在此页刷新报告审查。</span></div>`;
 if(panel==='caption')$('view').innerHTML+=`<div class="panel"><div class="row"><label>打标范围<select id="captionGroup">${groupsOptions('all',true)}</select></label><label>目录<select id="captionFolder">${foldersOptions()}</select></label><button class="primary" data-action="caption">按组加入打标队列</button></div>
 <div class="row caption-settings">
 <label>打标长边<select id="captionSide"><option value="768">768</option><option value="1024" selected>1024（默认）</option><option value="2048">2048</option><option value="0">原图</option></select></label>
 <label>输出 token 上限<input id="captionTokens" type="number" value="700" min="256" max="2048"></label>
 <label>批量<select id="captionBatch"><option value="1">1 张（默认）</option><option value="2">2 张</option><option value="4">4 张</option></select></label>
 </div><p class="muted">补充提示词在工作集与分组页保存；模型、精度和重打使用下方设置。批量选项会增加显存占用。不会直接写训练txt，请到审查页一览后写入。</p></div>`;
 if(panel==='crop'||panel==='caption')$('view').innerHTML+=`<div class="panel row"><label>将下方选择的成品分到组<select id="editorAssignGroup">${groupsOptions()}</select></label><button data-action="assignEditor">分配选中成品并保存</button><span class="muted">使用下方“选择成品”复选框；全身与脸分别选择。</span></div>`;
 $('view').innerHTML+=`<div class="panel" style="padding:8px"><iframe id="legacy" title="${routes[panel]}原有操作界面" src="/?embed=${panel}&dataset=${encodeURIComponent(state.active)}"></iframe></div>`;
}

async function captionJob(image,redo=false,scope={}){let frame=$('legacy')?.contentDocument;let val=(id,def)=>frame?.getElementById(id)?.value??def;
 let [model,precision]=val('v_model','8b-nf4').split('-');let job=await post('caption',{group:$('captionGroup')?.value||'all',folder:image?'all':scope.folder||$('captionFolder')?.value||'all',face_all:!!scope.face_all,images:image?[image]:[],redo:redo||frame?.getElementById('v_redo')?.checked,model,precision,max_side:Number($('captionSide').value),max_tokens:Number($('captionTokens').value),batch_size:Number($('captionBatch').value),limit:Number(val('v_limit','0'))});queueNotice(`任务 ${job.id} 已加入公共队列。`);}

function renderReview(){review=null;$('view').innerHTML+=`<p class="lede">按组预览触发词、附加文本和最终caption。逐条审查后整批全文写入，不做词表匹配替换。</p><div class="panel"><div class="row"><label>训练分组<select id="reviewGroup">${groupsOptions('all',true)}</select></label><label>成品目录<select id="reviewFolder">${foldersOptions()}</select></label><label>预览来源<select id="reviewSource"><option value="annotation">优先最新打标JSON</option><option value="text">保留已有txt（人工全文）</option></select></label><button data-action="previewReview">加载最终文本</button><button class="primary" data-action="export" id="write" disabled>一键写入当前全部预览</button></div><p class="muted">“全部分组 + 全部目录”即全部成品。留出组可写caption，但不会加入训练。JSON不存在时保留已有txt；正文可在下方直接修改。</p><div class="row toolbar"><button data-action="reviewSelect">选择预览全部图片</button><button class="danger" data-action="reviewDelete">删除选中成品及标注</button></div><div id="reviewErrors" class="danger"></div><div class="gallery" id="reviewRows"></div></div>`;}
async function previewReview(){let n=epoch;let r=await post('review',{group:$('reviewGroup').value,folder:$('reviewFolder').value,source:$('reviewSource').value});if(n!==epoch||route!=='review')return;review=r;
 $('reviewErrors').textContent=r.errors.join('\n');$('write').disabled=!!r.errors.length||!r.rows.length;
 $('reviewRows').innerHTML=r.rows.map((r,i)=>`<div class="image-card"><label class="check"><input type="checkbox" data-review-pick="${i}">选择成品</label><img loading="lazy" src="/api/img?thumb=1&f=${encodeURIComponent(r.image)}"><div class="muted">${e(r.id)}</div><span class="pill">${e(r.group)} · ${r.use==='train'?'训练':'留出'}</span>${r.review_warnings?.length?`<p class="danger">待核对 ${e(r.review_warnings.join("、"))}</p>`:''}<textarea data-review="${i}" aria-label="${e(r.id)}最终文本">${e(r.caption)}</textarea><details><summary>原txt</summary><p>${e(r.old||'尚无txt')}</p></details></div>`).join('');}
async function exportReview(){if(!review)throw Error('请先加载最终文本');let edits={};document.querySelectorAll('[data-review]').forEach(t=>edits[review.rows[Number(t.dataset.review)].id]=t.value);let body={group:review.group,folder:review.folder,source:review.source,token:review.token,edits};let r=await post('export',body);if(r.needs_confirmation){if(!confirm(r.message))return false;r=await post('export',{...body,allow_unconfirmed:true});}msg(`已全文写入${r.written}张图片的txt。`);review=null;$('write').disabled=true;return true;}
function backendSelect(id,value){return `<label>训练后端<select id="${id}"><option value="">请选择模型后端</option>${options(backends.map(b=>[b.id,b.name+(b.experimental?' · 实验/候选':'')]),value)}</select></label>`;}
function renderTrain(){let doc=project.project;let weighted=project.assets.reduce((sum,a)=>{let g=doc.groups.find(g=>g.id===a.group_id);return sum+(g?.use==='train'?g.repeat:0);},0);
 $('view').innerHTML+=`<p class="lede">训练目标与模型后端独立。新工作集需明确选择模型；资源与环境沿用原 resources 位置。</p><div class="panel"><h2>模型与资源</h2>${backendSelect('backend',doc.backend_id)}<p id="backendInfo" class="muted"></p><details><summary>资源检查详情</summary><pre id="resourceCheck"></pre></details></div><div class="panel"><h2>训练参数</h2><div class="grid">${input('trainName','任务名称','run_'+new Date().toISOString().replace(/[-:TZ.]/g,'').slice(0,14))}${input('trainSteps','总步数',2500,'number')}${input('trainSave','保存间隔',250,'number')}${input('trainRank','Rank',16,'number')}${input('trainAccum','梯度累积',1,'number')}${input('trainLr','学习率','1e-4')}<fieldset id="trainRes" class="resolution-options"><legend>训练分辨率</legend>
 ${[512,768,1024].map(size=>`<label class="check"><input type="checkbox" value="${size}" checked> ${size}</label>`).join('')}</fieldset></div><label>验证图提示词（每行一条，最多10条，写实际组触发词）<textarea id="trainPrompts" placeholder="handstand_x，户外自然光，全身倒立"></textarea></label><p>${project.assets.length}张成品 · 加权采样${weighted}张/轮；留出组不训练。各组repeat在工作集页设置。</p><div class="table-wrap"><table><tr><th>组</th><th>触发词</th><th>图片数</th><th>repeat</th><th>用途</th></tr>${doc.groups.map(g=>`<tr><td>${e(g.name)}</td><td>${e(g.trigger)}</td><td>${project.assets.filter(a=>a.group_id===g.id).length}</td><td>${g.repeat}</td><td>${g.use==='train'?'训练':'留出'}</td></tr>`).join('')}</table></div><div class="row toolbar"><button data-action="trainPreview">预览真实配置</button><button class="primary" data-action="train">加入训练队列</button><a href="/help/training" target="_blank" rel="noopener">参数说明 ↗</a></div><pre id="configPreview"></pre></div>`;
 $('view').innerHTML+=`<details class="panel"><summary>一键自动流程（仅空工作集）</summary><p>按本页参数执行：${doc.goal==='person'?'CPU人脸体检→选keep→复制→身体/脸部截图':'CPU整图体检→选keep→复制→整图保留（不裁脸、不转正）'}→按组打标→自动写入→训练。自动标注未经人工审查。</p><div class="row">${input('pipelineSource','源目录绝对路径','')}<label>主体/整图训练组<select id="pipelineGroup">${groupsOptions()}</select></label><label>脸部组（人物适用）<select id="pipelineFace">${groupsOptions()}</select></label><label>自动打标模型<select id="pipelineCaption"><option value="4b">4B NF4</option><option value="8b">8B NF4</option></select></label><button data-action="pipeline">一键流程加入队列</button></div><p class="muted">组触发词须事先保存。不会自动改训练参数。已有原片/成品或中断成果时，用各页面接续，不覆盖重跑。</p></details>`;
 let trig=doc.groups.find(g=>g.use==='train'&&g.trigger)?.trigger||'';$('trainPrompts').value=trig?(state.goals.find(g=>g.id===doc.goal)?.sample_prompts||['{trigger}']).map(p=>p.replaceAll('{trigger}',trig)).join('\n'):'';backendInfo();}
function backendInfo(){let b=backends.find(b=>b.id===$('backend')?.value);$('backendInfo').textContent=b?b.status+'；'+(b.check.ok?'资源结构完整（不代表GPU已验证）':'资源未就绪'):'请选择后端；轻量审查无需模型。';$('resourceCheck').textContent=b?JSON.stringify(b.check,null,2):'';}
function trainBody(){return {backend_id:$('backend').value,name:$('trainName').value,steps:Number($('trainSteps').value),save_every:Number($('trainSave').value),rank:Number($('trainRank').value),accum:Number($('trainAccum').value),lr:$('trainLr').value,resolution_label:[...$('trainRes').querySelectorAll('input:checked')].map(input=>input.value).join('+'),prompts:$('trainPrompts').value.split('\n').map(x=>x.trim()).filter(Boolean)};}
async function addTrain(preview=false){let body=trainBody();let r=await post(preview?'train-preview':'train',body);if(r.needs_confirmation){if(!confirm(r.message))return;r=await post('train',{...body,allow_unconfirmed:true});}if(preview)$('configPreview').textContent=JSON.stringify(r,null,2);else queueNotice(`训练任务 ${r.id} 已加入公共队列。`);}
async function refreshQueue(){let n=epoch;let d=await api('/api/v2/queue');if(n!==epoch)return;queue=(d.jobs||[]).slice().sort((a,b)=>(b._order||0)-(a._order||0));$('activity').textContent=d.running?'公共队列执行中':'公共队列空闲';if(route!=='queue'||!$('queueTable'))return;
 $('queueStatus').textContent=d.running?'执行中':'空闲';qpage=Math.max(1,Math.min(qpage,Math.ceil(queue.length/10)||1));let rows=queue.slice((qpage-1)*10,qpage*10);let signature=JSON.stringify([d.running,qpage,rows,queue.length]);if($('queueTable').dataset.signature===signature)return;let open=new Set([...document.querySelectorAll('#queueTable details[open][data-job]')].map(el=>el.dataset.job));$('queueTable').dataset.signature=signature;
 $('queueTable').innerHTML=`<div class="panel table-wrap"><table><thead><tr><th>任务 / 工作集</th><th>类型</th><th>状态</th><th>开始</th><th>结束</th><th>操作</th></tr></thead><tbody>${rows.map(j=>`<tr class="job-${e(j.status)}"><td>${e(j.name)}<br><span class="muted">${e((j._dataset||'').replace(/\\/g,'/').split('/').pop())} · ${e(j.id)}</span><details data-job="${e(j.uid)}" ${open.has(j.uid)?'open':''}><summary>任务快照</summary><pre>${e(JSON.stringify(j.snapshot_summary,null,2))}</pre></details></td><td>${e({v2_pipeline:'一键流程',whole_crop:'整图保留',group_caption:'按组打标',comparison:'比较',train:'训练',crop:'截图',caption:'打标',translate:'翻译'}[j.kind||'train']||j.kind)}</td><td><span class="muted">${e(j.backend_id||j.caption_model||'')}</span><br>${e(j.stop_requested ? '正在停止' : ({queued:'等待中',running:'执行中',done:'已完成',failed:'异常',stopped:'已停止'}[j.status] || j.status))}${j.stage?'<br>'+e(j.stage):''}${j.error?'<details><summary>错误</summary>'+e(j.error)+'</details>':''}</td><td>${e(j.started||'—')}</td><td>${e(j.finished||'—')}</td><td><button data-action="jobLog" data-id="${e(j.uid)}">日志</button>${['failed','stopped'].includes(j.status)?` <button data-action="retry" data-id="${e(j.uid)}">重试</button>${['train','pipeline','v2_pipeline'].includes(j.kind||'train') && (j.kind==='train'||j.snapshot)?` <button data-action="resume" data-id="${e(j.uid)}">断点续训</button>`:''}`:''}${['queued','running'].includes(j.status) && !j.stop_requested?` <button data-action="stopJob" data-id="${e(j.uid)}">停止</button> <button data-action="remove" data-id="${e(j.uid)}" data-running="${j.status==='running'}">移除</button>`:''}</td></tr>`).join('')||'<tr><td colspan="6">暂无任务</td></tr>'}</tbody></table><div class="row toolbar"><button data-action="prev" ${qpage===1?'disabled':''}>上一页</button><span>第${qpage}/${Math.ceil(queue.length/10)||1}页 · 共${queue.length}条</span><button data-action="next" ${qpage*10>=queue.length?'disabled':''}>下一页</button></div></div>`;}
async function loadLog(latest = false) {
    const log = $('log');
    const id = logid;
    if (!id || !log) return;
    const data = await api('/api/tail?id=' + encodeURIComponent(id));
    if (id !== logid || log !== $('log')) return;
    const follow = latest || log.dataset.job !== id || log.scrollHeight - log.scrollTop - log.clientHeight < 24;
    const position = log.scrollTop;
    log.textContent = Array.isArray(data.lines) ? data.lines.join('\n') : (data.lines || '尚无日志');
    log.dataset.job = id;
    log.scrollTop = follow ? log.scrollHeight : position;
}

async function changeJob(button, action) {
    if (action === 'remove' && button.dataset.running === 'true' &&
        !confirm('停止并移除这个任务？已写入的成果会保留。')) return;
    await api('/api/v2/queue/' + action, {id: button.dataset.id});
    await refreshQueue();
}

let files = [];
let catalogSources = [];

async function renderEvaluation() {
    matrixData = null;
    matrixWasTraining = false;
    $('view').innerHTML += `<div class="row toolbar"><button class="primary" id="viewMatrix" data-action="viewMatrix" aria-pressed="true">训练验证图</button><button id="viewRegeneration" data-action="viewRegeneration" aria-pressed="false">LoRA 重新出图</button></div>
        <div id="matrixPanel">${matrixControls()}</div><div id="regeneration" hidden></div>`;
    await refreshMatrix();
}

async function showEvaluation(showMatrix) {
    $('matrixPanel').hidden = !showMatrix;
    $('regeneration').hidden = showMatrix;
    for (const [id, active] of [['viewMatrix', showMatrix], ['viewRegeneration', !showMatrix]]) {
        $(id).classList.toggle('primary', active);
        $(id).setAttribute('aria-pressed', String(active));
    }
    if (!showMatrix && !$('evalMode')) await renderRegeneration();
}

async function renderRegeneration() {
    const panel = $('regeneration');
    const {files: ownFiles} = await api('/api/v2/catalog');
    if (panel !== $('regeneration')) return;
    files = ownFiles;
    catalogSources = [{label: state.active, files}];
    const selectFiles = options(files.map(f=>[f.path,f.path]),'');
    const first = backends.find(b=>b.id===project.project.backend_id)||null;
 $('regeneration').innerHTML=`<div class="panel"><h2>比较来源</h2><details><summary>追加来源</summary>
 <div class="row"><label>其他工作集<select id="extraDataset"><option value="">选择工作集</option>${options(state.datasets.filter(d=>d.name!==state.active).map(d=>[d.name,d.name]),'')}</select></label><button data-action="addCatalogDataset">追加工作集</button></div>
 <div class="row">${input('extraPath','LoRA 文件或输出目录的绝对路径','')}<button data-action="addCatalogPath">追加路径</button></div>
 <div id="extraSources" class="row"></div></details><label>方式<select id="evalMode"><option value="checkpoints">跨输出检查点比较</option><option value="weights">两个LoRA权重组合</option></select></label><div id="checkpointChoices">${catalogRows()}</div><div id="weightChoices" hidden><label>A LoRA<select id="evalA">${selectFiles}</select></label>${input('remoteA','A在ComfyUI中的名称（可留空自动匹配唯一同名文件）','')}<label>B LoRA<select id="evalB">${selectFiles}</select></label>${input('remoteB','B在ComfyUI中的名称（可留空）','')}<div class="row">${input('weightsA','A权重（逗号分隔）','0.5,0.8,1')}${input('weightsB','B权重（逗号分隔）','0.5,0.8,1')}</div><label class="check"><input id="evalControls" type="checkbox" checked>增加A-only / B-only对照</label></div><label class="check"><input id="allowUnknown" type="checkbox">已核对未知来源LoRA与所选底模的兼容性</label><label class="check"><input id="allowCross" type="checkbox">本次专门进行跨底模兼容测试</label><label class="check"><input id="evalBase" type="checkbox" checked>增加不加载LoRA的底模对照</label></div>
 <div class="panel"><h2>推理设置</h2><div class="grid">${backendSelect('evalBackend',first?.id||'')}${input('evalAddr','ComfyUI地址','http://127.0.0.1:8188')}${input('evalUnet','ComfyUI主模型文件名','')}${input('evalClip','文本编码器文件名','qwen_3_4b.safetensors')}${input('evalVae','VAE文件名','ae.safetensors')}${input('evalWidth','宽度',768,'number')}${input('evalHeight','高度',1024,'number')}${input('evalSteps','推理步数',first?.sample_steps||8,'number')}${input('evalCfg','CFG',first?.cfg||1,'number')}${input('evalSeeds','固定种子（逗号分隔）','42')}${input('evalStrength','检查点比较LoRA权重',1,'number')}</div><label>提示词（每行一条）<textarea id="evalPrompts"></textarea></label><label>负面提示词<textarea id="evalNegative"></textarea></label><p class="muted">ComfyUI需能读取这些LoRA。可用extra_model_paths.yaml把workspace设为LoRA搜索目录；程序不会复制权重。重名时请指定准确名称。不同底模的LoRA请分开比较。</p><div class="row"><button data-action="evalPreview">预览实际格数</button><button class="primary" data-action="evalEnqueue">全部比较加入队列</button><span id="evalCount"></span></div></div><div class="panel"><h2>本工作集比较结果</h2><button data-action="results">刷新结果</button><div id="evalResults"></div></div>`;
 if(files.length>1)$('evalB').selectedIndex=1;
 const settings=await api('/api/settings');
 if(panel!==$('regeneration'))return;
 if(settings.comfy_addr)$('evalAddr').value=settings.comfy_addr;
 await results();
}

function updateCatalogControls() {
    const choices = new Map([...document.querySelectorAll('[data-checkpoint]')].map(el => {
        const index = Number(el.dataset.checkpoint);
        return [files[index].path, {checked: el.checked, remote: document.querySelector(`[data-remote="${index}"]`).value}];
    }));
    const a = $('evalA').value, b = $('evalB').value;
    files = [...new Map(catalogSources.flatMap(source => source.files.map(file => [file.path,file]))).values()];
    $('checkpointChoices').innerHTML = catalogRows();
    document.querySelectorAll('[data-checkpoint]').forEach(el => {
        const index = Number(el.dataset.checkpoint);
        const choice = choices.get(files[index].path);
        if (!choice) return;
        el.checked = choice.checked;
        document.querySelector(`[data-remote="${index}"]`).value = choice.remote;
    });
    const items = files.map(file => [file.path,file.path]);
    $('evalA').innerHTML = options(items,a);
    $('evalB').innerHTML = options(items,b);
    if (!files.some(file => file.path === a)) $('remoteA').value = '';
    if (!files.some(file => file.path === b)) $('remoteB').value = '';
    if (!b && files.length > 1) $('evalB').selectedIndex = 1;
    $('extraSources').innerHTML = catalogSources.slice(1).map((source,index) =>
        `<button data-action="removeCatalogSource" data-index="${index+1}" aria-label="移除 ${e(source.label)}">${e(source.label)} ×</button>`).join('');
}

async function appendCatalog(byPath) {
    const panel = $('regeneration');
    const label = $(byPath ? 'extraPath' : 'extraDataset').value.trim();
    if (!label) throw Error(byPath ? '请填写绝对路径' : '请选择其他工作集');
    if (catalogSources.some(source => source.label === label)) return;
    const data = await (byPath ? post('catalog/path',{path:label}) : api('/api/v2/catalog?dataset='+encodeURIComponent(label)));
    if (panel !== $('regeneration')) return;
    if (!data.files.length) throw Error('指定工作集没有找到 LoRA 权重');
    if (catalogSources.some(source => source.label === label)) return;
    catalogSources.push({label,files:data.files});
    updateCatalogControls();
}

function catalogRows(){let current='';return files.map((f,i)=>{let key=f.dataset+'/'+f.run;let title=key!==current?`<div class="run-heading">${e(key)}</div>`:'';current=key;return title+`<div class="row"><label class="check"><input type="checkbox" data-checkpoint="${i}">${e(f.path)}</label><input data-remote="${i}" placeholder="ComfyUI名称（可留空）" aria-label="${e(f.path)}的ComfyUI名称" style="max-width:280px"></div>`;}).join('')||'<p class="muted">当前所选来源没有 LoRA 权重。</p>';}
function evalBody(){const source=(path,remote_name)=>({path,remote_name,external:files.find(f=>f.path===path)?.external===true});let selected=[...document.querySelectorAll('[data-checkpoint]:checked')].map(el=>source(files[Number(el.dataset.checkpoint)].path,document.querySelector(`[data-remote="${el.dataset.checkpoint}"]`).value));let nums=id=>$(id).value.split(/[,，\s]+/).filter(Boolean).map(Number);return {mode:$('evalMode').value,allow_unknown_backend:$('allowUnknown').checked,allow_cross_backend:$('allowCross').checked,backend_id:$('evalBackend').value,addr:$('evalAddr').value,checkpoints:selected,a:source($('evalA').value,$('remoteA').value),b:source($('evalB').value,$('remoteB').value),weights_a:nums('weightsA'),weights_b:nums('weightsB'),controls:$('evalControls').checked,base:$('evalBase').checked,prompts:$('evalPrompts').value.split('\n').map(x=>x.trim()).filter(Boolean),seeds:nums('evalSeeds'),width:Number($('evalWidth').value),height:Number($('evalHeight').value),steps:Number($('evalSteps').value),cfg:Number($('evalCfg').value),negative:$('evalNegative').value,unet:$('evalUnet').value,clip:$('evalClip').value,vae:$('evalVae').value,strength:Number($('evalStrength').value)};}
async function results(){let d=await api('/api/v2/comparisons');if(!$('evalResults'))return;$('evalResults').innerHTML=d.items.map(i=>`<p><a target="_blank" rel="noopener" href="${e(i.url)}">${e(i.id)} ↗</a> · ${i.done}/${i.count} 完成 · ${i.failed}失败</p>`).join('')||'<p class="muted">尚无比较产物。执行后的每一格将立即保存，失败可从队列重试。</p>';}
async function assignEditor(){let selected=$('legacy')?.contentWindow?.v2SelectedImages?.(route)||[];if(!selected.length)throw Error('先在下方勾选成品');let latest=await api('/api/v2/project');let doc=latest.project,id=$('editorAssignGroup').value;let rels=selected.map(x=>x.replace(/\\/g,'/').split('/').slice(-2).join('/'));for(let rel of rels){if(!latest.assets.some(a=>a.id===rel))throw Error('图片归属已变化，请重新加载');doc.memberships[rel]=id;}await post('project',{project:doc,token:latest.token});project=await api('/api/v2/project');msg(`已保存${rels.length}张图片的训练分组。`);}
const actions={
 viewMatrix:()=>showEvaluation(true), viewRegeneration:()=>showEvaluation(false), refreshMatrix,
 swapMatrix:()=>{const d=$('trainingMatrix').dataset;d.swap=String(d.swap!=='true');renderMatrix();},
 addCatalogDataset:()=>appendCatalog(false), addCatalogPath:()=>appendCatalog(true),
 removeCatalogSource:el=>{catalogSources.splice(Number(el.dataset.index),1);updateCatalogControls();},
 cleanupResume:async()=>{
    const plan=await post('queue/cleanup');
    if (!plan.checkpoints && !plan.snapshots) {
        msg('当前工作集没有可清理的续训副本。');
        return;
    }
    const size=(plan.bytes / 1024 ** 3).toFixed(2);
    if (!confirm(`清理 ${plan.checkpoints} 份旧断点和 ${plan.snapshots} 份无续训用途的图片快照，约 ${size} GiB？训练输出和验证图保留。`)) return;
    const result=await post('queue/cleanup',{apply:true});
    msg(`已清理 ${result.checkpoints} 份旧断点和 ${result.snapshots} 份图片快照。`);
 },
 pipeline:async()=>{if(!confirm('将自动采用keep并写入未经人工审查的标注，随后按本页参数训练。确认加入队列？'))return;let body={...trainBody(),source:$('pipelineSource').value,group:$('pipelineGroup').value,face_group:$('pipelineFace').value,caption_model:$('pipelineCaption').value};let r=await post('pipeline',body);queueNotice(`自动流程 ${r.id} 已加入公共队列。`);},assignEditor,reviewSelect:async()=>{document.querySelectorAll('[data-review-pick]').forEach(el=>el.checked=true);},reviewDelete:async()=>{if(!review)throw Error('先加载预览');let images=[...document.querySelectorAll('[data-review-pick]:checked')].map(el=>review.rows[Number(el.dataset.reviewPick)].image);if(!images.length)throw Error('先选择成品');let body={images,all_derived:false};let p=await api('/api/images/delete-preview',body);if(!confirm(`将物理删除${p.image_count}张成品及关联标注，共${p.file_count}个文件，原片保留。继续？`))return;await api('/api/images/delete',{...body,token:p.token});review=null;$('reviewRows').innerHTML='';$('write').disabled=true;msg('选中成品已删除，原片保留。请重新加载预览。');},create:async()=>{await post('create',{goal:$('newGoal').value,name:$('newName').value});await reload();},saveGroups,
 addGroup:async()=>{project.project=collectGroups();project.project.groups.push({id:'g_'+crypto.randomUUID().replaceAll('-',''),name:'新分组',trigger:'',repeat:1,use:'train',prompt:'',extra:'',bind:project.project.goal==='person'?'on':'off',lang:'cn'});dirty=true;renderWorkspaceReset();},
 deleteGroup:async el=>{let doc=collectGroups(),id=el.dataset.id;if(project.assets.some(a=>doc.memberships[a.id]===id))throw Error('此组仍有图片归属，请先把图片分配到其他组，再删除。');for(let [rel,gid] of Object.entries(doc.memberships)){if(gid===id)delete doc.memberships[rel];}if(doc.groups.length===1)throw Error('至少保留一个分组');doc.groups=doc.groups.filter(g=>g.id!==id);project.project=doc;dirty=true;renderWorkspaceReset();},
 selectVisible:async()=>{project.assets.filter(a=>$('assetFolder').value==='all'||a.id.split('/')[0]===$('assetFolder').value).forEach(a=>selection.add(a.id));renderAssets();},clearSelection:async()=>{selection.clear();renderAssets();},
 family:async()=>{if(!selection.size)throw Error('先选择图片');project.project=collectGroups();let metas=project.project.assets_meta||={};selection.forEach(rel=>metas[rel]={...(metas[rel]||{}),family:$('familyName').value.trim()});dirty=true;msg('参考族标记已编辑，请保存分组。训练和留出使用同族时会提示。');},
 assign:async()=>{if(!selection.size)throw Error('先选择图片');project.project=collectGroups();let id=$('assignGroup').value;selection.forEach(rel=>{project.project.memberships[rel]=id;let a=project.assets.find(a=>a.id===rel);if(a)a.group_id=id;});dirty=true;renderAssets();},
 wholeCrop:async()=>{let r=await post('crop',{stem:$('wholeStem').value});queueNotice(`整图保留任务 ${r.id} 已加入公共队列。`);},caption:()=>captionJob(),previewReview,export:exportReview,trainPreview:()=>addTrain(true),train:()=>addTrain(),
 start:async()=>{let r=await api('/api/start',{});await refreshQueue();if(r.ok)queueNotice('公共队列已开始执行。');},stop:async()=>{if(confirm('停止当前任务，并停止等待中的跨工作集队列？已提交给ComfyUI的任务由其远程队列管理。')){await api('/api/stop',{});await refreshQueue();}},clear:async()=>{await api('/api/clear_done',{});await refreshQueue();},
 prev:async()=>{qpage--;await refreshQueue();},next:async()=>{qpage++;await refreshQueue();},jobLog:async el=>{logid=el.dataset.id;await loadLog(true);},log:()=>loadLog(true),resume:async el=>{let r=await api('/api/resume',{id:el.dataset.id});await refreshQueue();queueNotice(`已加入续训队列，从第 ${r.step} 步恢复。`);},retry:async el=>{let job=await api('/api/retry',{id:el.dataset.id});await refreshQueue();queueNotice(`重试任务 ${job.id} 已加入队列。`);},
 stopJob:async el=>changeJob(el, 'stop'),
 remove:async el=>changeJob(el, 'remove'),
 evalPreview:async()=>{let r=await post('comparison-preview',evalBody());$('evalCount').textContent=`实际生成${r.count}张`;},evalEnqueue:async()=>{let body=evalBody();let p=await post('comparison-preview',body);if(!confirm(`将生成${p.count}张比较图，加入公共队列？`))return;let r=await post('comparison',body);queueNotice(`比较任务 ${r.id} 已加入公共队列，共 ${p.count} 格。`);},results};
function renderWorkspaceReset(){$('view').innerHTML='<h1>工作集与分组</h1>';renderWorkspace();}
document.addEventListener('click',ev=>{let nav=ev.target.closest('nav a');if(nav){ev.preventDefault();run(()=>go(nav.hash.slice(2)));return;}let el=ev.target.closest('[data-action]');if(el&&!el.disabled){el.disabled=true;run(()=>actions[el.dataset.action]?.(el)).finally(()=>{if(el.isConnected)el.disabled=false;});}});
document.addEventListener('change',ev=>{let el=ev.target;if(el.dataset.pick){el.checked?selection.add(el.dataset.pick):selection.delete(el.dataset.pick);renderAssets();}if(el.id==='newGoal')$('newName').value=nextName(el.value);if(el.id==='assetFolder')renderAssets();if(el.closest('[data-gid]')||['editGoal','savedBackend'].includes(el.id))dirty=true;if(el.id==='backend')backendInfo();if(['reviewGroup','reviewFolder','reviewSource'].includes(el.id)){review=null;$('write').disabled=true;}if(el.id==='matrixAxis')renderMatrix(true);if(el.id==='matrixValue')renderMatrix();if(el.id==='evalMode'){$('checkpointChoices').hidden=el.value==='weights';$('weightChoices').hidden=el.value!=='weights';}if(el.id==='evalBackend'){let b=backends.find(b=>b.id===el.value);if(b){$('evalSteps').value=b.sample_steps||8;$('evalCfg').value=b.cfg||1;}}});
document.addEventListener('input',ev=>{if(ev.target.closest('[data-gid]'))dirty=true;});
$('openWorkspace').onclick=()=>run(async()=>{const path=$('workspace').value;if(!await confirmLeave())return;await api('/api/workspace',{path});await reload();});
$('dataset').onchange=()=>run(async()=>{const name=$('dataset').value;if(!name||!await confirmLeave()){$('dataset').value=state.active;return;}await post('select',{name});await reload();});
window.addEventListener('hashchange', () => run(async () => {
    if (dirty || reviewEdited() || captionDraft()) {
        const next = location.hash;
        history.replaceState(null, '', '#/' + route);
        if (!await confirmLeave()) return;
        history.replaceState(null, '', next);
    }
    await render();
}));
window.addEventListener('beforeunload', ev => {
    if (dirty || reviewEdited() || captionDraft()) { ev.preventDefault(); ev.returnValue = ''; }
});
window.V2={go,queueNotice,captionJob:(...args)=>run(()=>captionJob(...args)),reload:()=>run(reload)};
const header = document.querySelector('body > header');
const workflow = document.querySelector('.shell > aside');
const compactWorkflow = matchMedia('(max-width:700px)');
const updateStickyOffsets = () => {
    document.documentElement.style.setProperty('--header-height', header.offsetHeight+'px');
    document.documentElement.style.setProperty('--workflow-height', (compactWorkflow.matches ? workflow.offsetHeight : 0)+'px');
};
const layoutObserver = new ResizeObserver(updateStickyOffsets);
layoutObserver.observe(header);
layoutObserver.observe(workflow);
compactWorkflow.addEventListener('change',updateStickyOffsets);
setInterval(()=>{if(state.workspace)refreshQueue().catch(err=>msg(err.message));},3000);setInterval(()=>{if(route==='queue')run(()=>loadLog());},300000);
setInterval(()=>{
    if (!$('matrixPanel') || $('matrixPanel').hidden || document.hidden) return;
    const current = queue.some(job=>job.status==='running' && ['train','pipeline','v2_pipeline'].includes(job.kind||'train') &&
        (job._dataset||'').replace(/\\/g,'/').split('/').pop()===state.active);
    if (current || matrixWasTraining) refreshMatrix().catch(error=>msg(error.message));
    matrixWasTraining = current;
},10000);
run(async()=>{let saved=await api('/api/workspace');$('workspace').value=saved.path||saved.saved||'';if(saved.error_note)msg(saved.error_note);await reload();});
