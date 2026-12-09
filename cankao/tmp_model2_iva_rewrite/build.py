from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED
from copy import deepcopy as cp
from lxml import etree as E
import json, re, posixpath

P=Path(__file__).parent
NS={'w':'http://schemas.openxmlformats.org/wordprocessingml/2006/main','r':'http://schemas.openxmlformats.org/officeDocument/2006/relationships','v':'urn:schemas-microsoft-com:vml','o':'urn:schemas-microsoft-com:office:office'}
W=NS['w']; R=NS['r']; PR='http://schemas.openxmlformats.org/package/2006/relationships'
def el(n,**attrs):
    x=E.Element('{'+W+'}'+n)
    for k,v in attrs.items(): x.set('{'+W+'}'+k,str(v))
    return x
def add(parent,n,**attrs):
    x=el(n,**attrs);parent.append(x);return x
with ZipFile(P/'anchor.docx') as z: package={n:z.read(n) for n in z.namelist()}
root=E.fromstring(package['word/document.xml']);body=root.find('w:body',NS)
saved_prefix=[E.tostring(x) for x in list(body)[:151]]
old_objects=root.xpath('.//w:object',namespaces=NS)
old_runs={i:cp(o.getparent()) for i,o in enumerate(old_objects)}
rels=E.fromstring(package['word/_rels/document.xml.rels'])
with ZipFile(P/'native.docx') as z: lib={n:z.read(n) for n in z.namelist()}
lroot=E.fromstring(lib['word/document.xml'])
lrels=E.fromstring(lib['word/_rels/document.xml.rels'])
lr={x.get('Id'):x for x in lrels}
manifest=json.loads((P/'manifest.json').read_text(encoding='utf-8'))['equations']
libobjs=lroot.xpath('.//w:object',namespaces=NS)
assert len(libobjs)==len(manifest),(len(libobjs),len(manifest))
new_runs={}
for i,(spec,obj) in enumerate(zip(manifest,libobjs)):
    run=cp(obj.getparent())
    for node in run.iter():
        for a,val in list(node.attrib.items()):
            if a.startswith('{'+R+'}'):
                rel=lr[val];target=posixpath.normpath(posixpath.join('word',rel.get('Target')))
                ext=Path(target).suffix;dest='word/'+('embeddings/' if '/embeddings/' in target else 'media/')+f'iva_rewrite_{i}_{len(new_runs)}_{len(package)}'+ext
                package[dest]=lib[target]
                nr=cp(rel);newid=f'rIdIVARewrite{i}_{len(package)}';nr.set('Id',newid);nr.set('Target',dest[5:]);rels.append(nr);node.set(a,newid)
    shape=run.find('.//v:shape',NS);ole=run.find('.//o:OLEObject',NS)
    sid=f'_x0000_i1900{i:04d}';shape.set('id',sid);ole.set('ShapeID',sid);ole.set('ObjectID',f'_1190000{i:04d}')
    new_runs[spec['id'].removeprefix('rewrite_')]=run

pp=cp(body[151].find('w:pPr',NS));rp=cp(body[151].find('w:r/w:rPr',NS))
def txt(s):
    r=el('r');r.append(cp(rp));t=add(r,'t');t.set('{http://www.w3.org/XML/1998/namespace}space','preserve');t.text=s;return r
def para(s='',eq=None,align=None,keep=False):
    p=el('p');p.append(cp(pp))
    ppr=p[0]
    if align:
        for n in list(ppr):
            if E.QName(n).localname in ('jc','spacing','ind','keepNext','keepLines'):ppr.remove(n)
        add(ppr,'jc',val=align);add(ppr,'spacing',before=0,after=0,line=240,lineRule='auto')
    if keep:add(ppr,'keepNext')
    if eq is not None:p.append(cp(eq))
    else:
        for part in re.split(r'(\{\{(?:old_\d+|new_\w+)\}\})',s):
            if part.startswith('{{old_'):p.append(cp(old_runs[int(part[6:-2])]))
            elif part.startswith('{{new_'):p.append(cp(new_runs[part[6:-2]]))
            elif part:p.append(txt(part))
    return p
def table(widths):
    t=el('tbl');pr=add(t,'tblPr');add(pr,'tblW',w=sum(widths),type='dxa');add(pr,'tblLayout',type='fixed');add(pr,'jc',val='center')
    b=add(pr,'tblBorders')
    for n in ('top','left','bottom','right','insideH','insideV'):add(b,n,val='nil')
    m=add(pr,'tblCellMar')
    for n,w in [('top',12),('left',15),('bottom',12),('right',15)]:add(m,n,w=w,type='dxa')
    grid=add(t,'tblGrid')
    for w in widths:add(grid,'gridCol',w=w)
    return t
def cell(row,width,paragraph,merge=None):
    c=add(row,'tc');pr=add(c,'tcPr');add(pr,'tcW',w=width,type='dxa');add(pr,'vAlign',val='center')
    if merge:add(pr,'vMerge',val=merge)
    c.append(paragraph);return c
def display(run,number):
    t=table([7506,800]);row=add(t,'tr');add(add(row,'trPr'),'cantSplit')
    cell(row,7506,para(eq=run,align='center'));cell(row,800,para(f'（{number}）',align='right'));return t
def model(key,items,number):
    t=table([6406,1100,800]);rows=[(key,''),('s.t.','')]+items
    for i,(k,label) in enumerate(rows):
        row=add(t,'tr');add(add(row,'trPr'),'cantSplit')
        keep=i<len(rows)-1
        p=para('s.t.',align='left',keep=keep) if k=='s.t.' else para(eq=new_runs[k],align='left',keep=keep)
        cell(row,6406,p)
        labelcell=cell(row,1100,para('（'+label+'）' if label else '',align='right',keep=keep))
        add(labelcell.find('w:tcPr',NS),'noWrap')
        cell(row,800,para(f'（{number}）' if i==0 else '',align='right'),merge='restart' if i==0 else 'continue')
    return t

for node in list(body)[151:-1]:body.remove(node)
nodes=[]
def prose(s):nodes.append(para(s))
prose('联合优化问题P0包含离散缓存与卸载决策、连续UAV运动控制及CPU资源分配，变量通过服务可用性、通信条件和任务完成时延耦合。将其组织为上层服务供给优化与下层任务执行优化，并以任务执行的最优响应评价服务供给方案。两层决策变量分别表示为')
nodes.append(display(old_runs[150],39))
prose('其中，{{old_151}}包含全运行周期的缓存配置、UAV位置及速度控制，{{old_152}}包含当前基础时隙的任务卸载和CPU分配。缓存配置与位置的索引为{{old_153}}，速度控制的索引为{{old_154}}。缓存采用慢时间尺度事件更新，UAV运动控制采用中间时间尺度事件更新，任务执行采用短时间尺度逐时隙决策；两层划分不合并三个时间尺度。')
prose('上层通过服务供给状态决定可选执行节点及通信条件，并将下层最优归一化平均任务完成时延纳入累计综合效用，建立')
nodes.append(model('p1', [('c1','C1'),('c7','C7'),('c8','C8'),('c9','C9'),('c10cache','C10'),('c11','C11'),('c12','C12'),('c13','C13'),('c14','C14')],40))
prose('其中，{{old_156}}为下层任务执行问题的最优时延值。上层保留缓存容量、缓存二元性、UAV空间与运动约束及两类保持关系；位置和速度仍为二维向量，初始缓存与初始位置为给定场景参数。C13仅在缓存更新集合的补集上要求配置保持不变，触发时允许重新选择配置。两类更新时间集合由事件触发机制在线产生，不是固定时间表或独立优化变量，具体触发判据留待后续建立。未触发速度更新时保持最近一次控制速度，位置仍逐时隙演化。')
prose('给定上层决策后，下层在当前通信可达性和服务缓存条件下选择执行节点并分配CPU资源，建立')
nodes.append(model('p2', [('c2','C2'),('c3','C3'),('c4','C4'),('c5','C5'),('c6','C6'),('c10offload','C10')],41))
prose('将上述约束在时隙t确定的条件可行域记为{{new_Yt}}。C3—C5保留缓存、位置与任务执行之间的条件耦合；云端资格仅由通信覆盖内的服务可用性决定，与边缘CPU负载无关。C10的缓存二元性归入P1，卸载二元性归入P2；CPU取值域已包含在C4中。下层最优值函数定义为')
nodes.append(display(old_runs[159],42))
prose('该值代入P1的时延项。当前约束不含跨时隙任务队列、持续CPU占用或执行进度，通信干扰与CPU竞争均限于同一时隙。因此，在上层序列和与触发规则一致的更新许可给定，且触发规则未对下层历史施加额外可行性限制时，有')
nodes.append(display(new_runs['product'],43))
prose('在各时隙条件可行域非空且时延最优值有限时，有限时域内的任务执行优化满足')
nodes.append(display(old_runs[160],44))
prose('逐时隙分解保留车辆之间的同频干扰和CPU竞争，并不表示各车辆独立优化。当{{old_161}}时，下层时延最小化与P0的条件最优响应方向一致；在上述分解条件下，全局优化嵌套表达保留原目标的最优值。现有权重允许{{old_162}}，此时P2仅提供额外的时延择优准则，不能据此认定全部权重取值下的最优决策集合等价。')
prose('C4的严格正CPU份额使可行域可能非闭，故以上采用上、下确界。对固定卸载配置，若各所选边缘任务均满足{{new_Lpos}}，则其CPU份额趋于零时计算时延发散；结合有限卸载配置及有限的可行时延值，可保证该条件下P2的最小值取得。现有任务计算需求定义未明确排除零计算量，零计算量任务与正计算量任务共享节点时，严格正份额可能使时延下确界无法取得，因而不作无条件取得性结论。上层最优值的取得亦未由上述分解证明；只有相应最优值取得时，才能使用最大值、最小值及对应最优解表述。')
prose('上层改变服务供给条件，下层逐时隙反馈任务执行结果。节点级负载状态信息{{old_163}}由卸载结果及任务计算需求确定，并反馈至后续UAV运动决策。若后续触发判据依赖历史负载，未来更新许可便与下层历史决策耦合，上述条件分解不能直接证明在线策略与P0全局等价，也不赋予在线决策未来任务信息。')
for n in nodes:body.insert(len(body)-1,n)
assert [E.tostring(x) for x in list(body)[:151]]==saved_prefix
package['word/document.xml']=E.tostring(root,xml_declaration=True,encoding='UTF-8',standalone=True)
package['word/_rels/document.xml.rels']=E.tostring(rels,xml_declaration=True,encoding='UTF-8',standalone=True)
with ZipFile(P/'candidate.docx','w',ZIP_DEFLATED) as z:
    for n,data in package.items():z.writestr(n,data)
print('Built candidate; third chapter + headings unchanged; new native equations:',len(new_runs))
