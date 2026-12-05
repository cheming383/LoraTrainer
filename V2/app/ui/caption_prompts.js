let PP_DOC=null, PP_DATASET='', PP_BASE='';
const PP_ENDPOINT = '/api/caption/prompts' + (new URLSearchParams(location.search).get('embed') === 'caption' ? '?typed=1' : '');
function ppFields(){return {name:val('pp_name'),system:document.getElementById('pp_system').value,face:document.getElementById('pp_face').value,user:document.getElementById('pp_user').value};}
function ppFingerprint(){return JSON.stringify([val('pp_list'),ppFields()]);}
function ppDirty(){return PP_BASE&&PP_BASE!==ppFingerprint();}
function ppSet(p){for(const k of ['name','system','face','user']){const el=document.getElementById('pp_'+k);el.value=p[k];el.readOnly=Boolean(p.builtin);}PP_BASE=ppFingerprint();}
function ppRender(doc){PP_DOC=doc;document.getElementById('pp_list').innerHTML='<option value="">新提示词组</option>'+doc.presets.map(p=>'<option value="'+esc(p.id)+'">'+esc(p.name)+(p.id===doc.selected?'（当前使用）':'')+'</option>').join('');document.getElementById('pp_list').value=doc.selected;ppSet(doc.presets.find(p=>p.id===doc.selected));}
async function refreshCaptionPromptName(){const epoch=VIEW_EPOCH;const d=await api(PP_ENDPOINT);if(epoch!==VIEW_EPOCH)return;document.getElementById('caption_prompt_name').textContent=d.error?'':('当前：'+d.presets.find(p=>p.id===d.selected).name);}
async function openCaptionPrompts(){const epoch=VIEW_EPOCH;const d=await api(PP_ENDPOINT);if(epoch!==VIEW_EPOCH)return;if(d.error){alert(d.error);return;}PP_DATASET=val('f_workdir');ppRender(d);document.getElementById('pp_status').textContent='';const dialog = document.getElementById('promptDialog');
if (window.frameElement) {
    window.frameElement.scrollIntoView({block: 'start'});
    dialog.dataset.embedded = '';
    dialog.style.setProperty('--prompt-available', Math.max(180, parent.innerHeight - 110) + 'px');
}
dialog.showModal();
dialog.querySelector('.prompt-body').scrollTop = 0;}
function chooseCaptionPrompt(){const id=val('pp_list');if(PP_BASE){const old=JSON.parse(PP_BASE);if(JSON.stringify(ppFields())!==JSON.stringify(old[1])&&!confirm('放弃未保存的修改？')){document.getElementById('pp_list').value=old[0];return;}}const p=PP_DOC.presets.find(p=>p.id===id);ppSet(p||{name:'新提示词组',...Object.fromEntries(['system','face','user'].map(k=>[k,PP_DOC.presets[0][k]]))});}
function newCaptionPrompt(){if(ppDirty()&&!confirm('以当前编辑内容建立副本？'))return;const p=ppFields();document.getElementById('pp_list').value='';ppSet({...p,name:p.name+' 副本'});}
async function ppUpdate(body){if(PP_DATASET!==val('f_workdir')){alert('工作集已切换，请重新打开设置');return;}const epoch=VIEW_EPOCH;const d=await api(PP_ENDPOINT,'POST',body);if(epoch!==VIEW_EPOCH)return;if(d.error){alert(d.error);return;}ppRender(d);await refreshCaptionPromptName();document.getElementById('pp_status').textContent='已保存；仅影响之后创建的打标任务。';return d;}
async function saveCaptionPrompt(){
    const id = val('pp_list');
    const builtin = PP_DOC.presets.some(p => p.id === id && p.builtin);
    const button = document.getElementById('pp_save');
    button.disabled = true;
    try {
        const result = await ppUpdate(builtin ? {op:'select',id} : {op:'save',id,prompt:ppFields()});
        if (result) document.getElementById('promptDialog').close();
        return Boolean(result);
    } finally {
        button.disabled = false;
    }
}
async function deleteCaptionPrompt(){const id=val('pp_list');if(!id||PP_DOC.presets.some(p=>p.id===id&&p.builtin)){alert('默认组不能删除');return;}if(confirm('删除此提示词组？已排队任务保留原提示词。'))await ppUpdate({op:'delete',id});}
function exportCaptionPrompts(){if(ppDirty()){alert('请先保存当前修改再导出');return;}const blob=new Blob([JSON.stringify({version:1,presets:PP_DOC.presets},null,2)],{type:'application/json'}),a=document.createElement('a'),url=URL.createObjectURL(blob);a.href=url;a.download='caption-prompts.json';a.click();setTimeout(()=>URL.revokeObjectURL(url),1000);}
async function importCaptionPrompts(input){try{const file=input.files[0];if(!file)return;if(file.size>2000000)throw Error('文件过大（上限2MB）');if(ppDirty()&&!confirm('导入将放弃尚未保存的编辑，继续？'))return;const doc=JSON.parse(await file.text());await ppUpdate({op:'import',presets:doc.presets});}catch(e){alert('导入失败：'+e.message);}finally{input.value='';}}
function closeCaptionPrompts(){if(ppDirty()&&!confirm('放弃未保存的修改？'))return;document.getElementById('promptDialog').close();}
document.getElementById('promptDialog').addEventListener('cancel',e=>{e.preventDefault();closeCaptionPrompts();});
