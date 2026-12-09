from pathlib import Path
from zipfile import ZipFile,ZIP_DEFLATED
from lxml import etree as E
from copy import deepcopy
from docx import Document
from docx.shared import Pt
import re,posixpath,json
p=Path(__file__).parent;ns={'w':'http://schemas.openxmlformats.org/wordprocessingml/2006/main','r':'http://schemas.openxmlformats.org/officeDocument/2006/relationships','v':'urn:schemas-microsoft-com:vml','o':'urn:schemas-microsoft-com:office:office'};W='{'+ns['w']+'}';R='{'+ns['r']+'}'
z=ZipFile(p/'anchor.docx');root=E.fromstring(z.read('word/document.xml'));body=root.find('w:body',ns);old=list(body);txt=lambda e:''.join(e.xpath('.//w:t/text()',namespaces=ns));assert txt(old[120])=='F. 系统效用与调整成本模型' and E.QName(old[-1]).localname=='sectPr'
rewrites={
1:'考虑由车辆、路侧单元（Roadside Unit，RSU）、无人机（Unmanned Aerial Vehicle，UAV）和云服务器组成的空地协同车联网系统。车辆产生计算任务并请求服务。RSU 沿道路固定部署，UAV 在固定高度 {{0}} 飞行；二者具备有限存储和计算能力，UAV 通过水平移动改变服务覆盖。云服务器存储全部服务实例并提供计算能力。',
2:'研究区域为 {{0}}，其中 {{1}}、{{2}} 分别为区域长度和宽度。',
3:'车辆、RSU 和 UAV 集合分别为 {{0}}，数量为 V、R、U，RSU 与 UAV 编号按节点类型区分。',
4:'边缘节点集合为 {{0}}，任务执行节点集合为 {{1}}，其中 {{2}} 表示云服务器；服务集合为 {{3}}。',
6:'系统运行时间划分为 {{0}} 个等长基础时隙，时隙长度为 {{1}}，时隙集合为 {{2}}，索引为 {{3}}。',
7:'系统按三个时间尺度组织决策：慢时间尺度按服务需求及空间分布变化触发缓存调整，未触发时保持配置；中间时间尺度根据车辆分布和边缘负载信息调整 UAV 移动控制。节点负载信息由任务执行和 CPU 分配结果形成，并反馈至后续移动决策。',
8:'短时间尺度在每个基础时隙确定任务执行节点和 CPU 份额。缓存配置决定可提供的服务，UAV 位置决定空间覆盖，二者共同限制边缘执行资格；卸载和 CPU 分配决定节点任务及资源使用。缓存与 UAV 控制可分别或协同触发，不设固定更新周期。',
9:'每辆车每个基础时隙产生一个任务。车辆 {{0}} 在时隙 {{1}} 的请求为 {{2}}，其中 {{3}} 为服务类型，{{4}} 为输入数据量（bit），{{5}} 为计算需求（cycle）。',
10:'任务服务类型 {{0}} 从集合 {{1}} 按固定 Zipf 分布抽取，请求概率为',
13:'车辆当前通信范围内存在缓存所需服务的边缘节点时，任务必须选择其中一个执行；否则上传云端。云端资格不由边缘 CPU 负载决定，不可直接通信的其他区域节点不能执行该任务，且不考虑跨区域任务转发或服务迁移。',
15:'边缘节点缓存变量定义为',
17:'取值 1 表示缓存，0 表示未缓存，容量约束为',
20:'初始缓存 {{0}} 由场景给定，满足二元取值和容量限制，不作为自由变量，并用于计算首时隙更新成本。',
21:'仅将新增服务实例的下载时间计为更新成本。节点 {{0}} 在时隙 {{1}} 的下载时间为',
23:'其中 {{0}}，{{1}} 为固定下载速率（bit/s）；删除服务或保持缓存不产生下载成本，不优化回传带宽，也不计多节点下载的回传竞争。',
24:'归一化系统缓存更新成本为',
26:'其中 {{0}} 为实际下载时间，{{1}} 为固定归一化参考时间，单位均为 s。',
27:'缓存采用事件触发更新，未触发时保持配置；触发仅允许重新选择，不强制改变内容。',
30:'该集合记录运行中的更新许可，不是预先已知的未来计划，首时隙也由触发机制决定。具体触发判据尚未确定。',
31:'缓存状态用于当期执行资格判断，下载时间仅计入更新成本，不再计入任务时延；不建模下载完成前的激活状态或部署完成时刻。',
33:'UAV 以固定高度 {{0}} 飞行，时隙开始时的水平位置为',
35:'位置单位为 m，时隙内的水平速度向量为',
37:'速度单位为 m/s，{{0}} 为基础时隙长度。位置定义在全部基础时隙，速度仅定义在前 T−1 个运动区间，位置更新为',
39:'最大水平飞行速度为 {{0}}（m/s），满足',
41:'水平位置满足飞行区域约束',
43:'最小安全水平距离 {{0}} 由场景给定，不同 UAV 满足',
45:'初始位置由场景给定并满足区域及安全距离约束：',
47:'观察期包含至少一个运动区间（{{0}}）。首次控制在第一个区间开始前执行，{{1}} 由该次决策确定，不另设初始速度参数。',
48:'各 UAV 的速度控制更新时间集合为',
50:'该集合记录实际更新时刻，不预设未来触发计划。最近一次控制时刻为',
52:'其中 {{0}} 为不晚于当前运动区间的最近控制时刻，首次控制保证其存在。执行速度为',
54:'未更新控制时保持最近确定的速度并继续移动，位置仍逐时隙演化；具体触发判据尚未确定。',
55:'{{0}} 对应前一运动区间的速度，单位水平移动距离能耗模型等价写为',
57:'其中 {{0}} 为单位水平移动距离的能耗系数，系统移动成本为',
59:'其中 {{0}} 为固定能耗归一化参考量。首时隙移动成本为零，后续仅计前一区间移动；零速度不产生移动能耗。',
62:'车辆与固定 RSU 的水平位置为 {{0}}、{{1}}，单位为 m；UAV 水平位置为 {{2}}。忽略 RSU 高度，实际通信距离为 {{3}}。固定覆盖半径为 {{4}}，通信条件为 {{5}}。',
63:'固定高度 {{0}} 下，车辆与 UAV 的三维通信距离为 {{1}}。',
64:'UAV 最大三维通信距离为 {{0}}（m），满足 {{1}} 以保证非零地面覆盖，通信条件为 {{2}}。车辆 {{3}} 在时隙 {{4}} 的可达边缘节点集合为 {{5}}。',
65:'任务执行变量为 {{0}}，其中 {{1}} 表示车辆 {{2}} 的任务由节点 {{3}} 执行，否则不选择该节点。',
66:'任务唯一执行约束为',
68:'当前可通信且缓存所需服务的节点集合为',
70:'该集合不包含 CPU 可行性判断，云端执行规则为',
72:'存在服务可用边缘节点时禁止云端执行，CPU 竞争不改变该资格，不考虑跨区域边缘任务转发。',
74:'边缘 CPU 分配比例定义为',
76:'节点选择、服务缓存和 CPU 分配满足',
78:'通信不可达的节点满足',
80:'同一边缘节点的 CPU 分配比例总和满足',
82:'计算时延仅对实际选中的边缘节点定义：',
84:'其中 {{0}} 为最大 CPU 频率（cycle/s），未选中节点不代入计算时延除式。',
85:'云端计算资源充足，每个上云任务获得固定有效频率，计算时延为',
87:'其中 {{0}} 为单任务有效 CPU 频率，而非共享总容量；不考虑云端 CPU 竞争或分配。',
89:'车辆与 RSU 之间采用大尺度路径损耗模型，信道功率增益为',
91:'其中 {{0}} 为参考功率增益，{{1}} 为无量纲路径损耗指数。距离数值以 m 计，参考增益须按相同单位标定。',
92:'对 {{0}}，车辆与 UAV 的通信仰角为',
94:'仰角以度计，空地链路具有 LoS 和 NLoS 两种状态，LoS 概率为',
96:'其中 {{0}}、{{1}} 为适用于角度制输入的环境参数，NLoS 概率为',
98:'传播状态 {{0}} 下的功率增益为',
100:'其中 {{0}}、{{1}} 分别为对应状态的参考功率增益和无量纲路径损耗指数，参考增益按相同距离单位标定。平均增益为',
102:'以 LoS/NLoS 概率加权平均功率增益计算等效速率，不将其解释为随机传输速率的严格期望。',
103:'对应 RSU 和 UAV 时，分别记 {{0}}、{{1}}，统一表示边缘链路增益。',
104:'边缘接入链路使用同一频段，上传速率为',
106:'其中 {{0}} 为固定带宽（Hz），{{1}} 为固定上传功率（W），{{2}} 为对应带宽内的噪声功率（W），均不作为优化变量。同一时隙选择同一节点的其他车辆产生干扰：',
108:'仅统计实际上传到同一节点的其他车辆，不计不同边缘接收节点之间的干扰。',
110:'向选定且通信可达的边缘节点上传输入数据的时延为',
112:'云端采用独立蜂窝上传链路，上传时延为',
114:'其中 {{0}} 为固定等效速率。云端链路不参与边缘同频干扰，也不优化其带宽或发射功率。',
116:'上传完成后开始计算，不考虑二者并行。仅对所选节点统计完成时延：',
118:'边缘计算采用所分配的 CPU 份额，云端计算采用固定单任务频率。不计任务或云端排队时延及结果下行时延，未选中节点不求值。',
121:'系统以缓存命中率和归一化任务完成时延评价性能，并计入缓存更新及 UAV 移动成本；节点负载强度仅为中间时间尺度移动控制提供状态信息。',
125:'按固定 Zipf 概率 {{0}} 对当前缓存供给能力加权，并对车辆取平均。仅可通信节点参与命中判断，多节点缓存同一服务只计一次，空可达集合的缓存数量和为零。该指标是固定请求分布下的预期值，不是当前样本命中率或未来位置预测，满足',
130:'其中 {{0}} 和 {{1}} 的单位均为 cycle，故 {{2}} 无量纲。该量衡量需求相对于单时隙最大能力的大小，并非 CPU 利用率或分配比例。任务时延可超过一个基础时隙，负载强度大于 1 不直接表示任务不可行。',
131:'节点负载状态用于后续 UAV 控制判断是否通过移动改善任务分布，不作为独立效用项。',
133:'归一化平均任务完成时延定义为',
135:'{{0}} 使用给定参考值 {{1}} 归一化。参考值不随当前决策变化，也不是截止期限，不设置任务时延硬约束。',
137:'时隙系统综合效用为',
139:'{{0}}、{{1}} 分别为已归一化的缓存和移动成本，不重复归一化。权重满足',
141:'{{0}}、{{1}} 及 {{2}}、{{3}} 均为给定全局参数。缓存命中率正向计入，时延和两项成本负向计入；节点负载强度不直接进入该函数。'
}
# Build prose from existing runs, preserving every native equation run byte-for-byte.
def rebuild(source,text):
 para=deepcopy(source);objects=[deepcopy(o.getparent()) for o in source.xpath('.//w:object',namespaces=ns)];expected=list(range(len(objects)));seen=[int(n) for n in re.findall(r'\{\{(\d+)\}\}',text)];assert sorted(seen)==expected,(seen,expected,text)
 rp=deepcopy(source.find('w:r/w:rPr',ns))
 for c in list(para):
  if c.tag!=W+'pPr':para.remove(c)
 for bit in re.split(r'(\{\{\d+\}\})',text):
  if re.fullmatch(r'\{\{\d+\}\}',bit):para.append(objects[int(bit[2:-2])])
  elif bit:
   rr=E.SubElement(para,W+'r')
   if rp is not None:rr.append(deepcopy(rp))
   tx=E.SubElement(rr,W+'t');tx.set('{http://www.w3.org/XML/1998/namespace}space','preserve');tx.text=bit
 return para
new=[]
for i,e in enumerate(old[:-1]):
 if i==119:continue # old latency-utility cross-reference; all substantive boundary text remains in F
 new.append(rebuild(e,rewrites[i]) if i in rewrites else deepcopy(e))
 if i==3:
  pp=new[-1].find('w:pPr',ns);jc=pp.find('w:jc',ns)
  if jc is None:jc=E.SubElement(pp,W+'jc')
  jc.set(W+'val','left')
removed=0
for e in new:
 for border in e.xpath('.//w:rPr/w:bdr|./w:pPr/w:pBdr',namespaces=ns):border.getparent().remove(border);removed+=1
assert removed==3,removed
# Map freshly authored MathType OLE objects into the existing package.
native=ZipFile(p/'native.docx');nr=E.fromstring(native.read('word/document.xml'));nrels={e.get('Id'):e for e in E.fromstring(native.read('word/_rels/document.xml.rels'))};rels=E.fromstring(z.read('word/_rels/document.xml.rels'));manifest=json.loads((p/'manifest.json').read_text(encoding='utf-8'));objects=nr.xpath('.//w:object',namespaces=ns);assert len(objects)==len(manifest['equations']);library={e['id'][7:]:o.getparent() for e,o in zip(manifest['equations'],objects)};extra={};serial=0

def mathrun(key):
 global serial
 serial+=1;run=deepcopy(library[key]);obj=run.find('w:object',ns)
 for j,(el,k,val) in enumerate([(el,k,v) for el in obj.iter() for k,v in el.attrib.items() if k.startswith(R)]):
  src=posixpath.normpath('word/'+nrels[val].get('Target'));dst='word/'+src.split('/')[1]+'/gfinal_'+str(serial)+'_'+str(j)+Path(src).suffix;assert dst not in z.namelist();extra[dst]=native.read(src);rid='rIdGFinal'+str(serial)+'_'+str(j);el.set(k,rid)
  rel=E.SubElement(rels,'{http://schemas.openxmlformats.org/package/2006/relationships}Relationship');rel.set('Id',rid);rel.set('Type',nrels[val].get('Type'));rel.set('Target',dst[5:])
 for sh in obj.xpath('.//v:shape',namespaces=ns):sh.set('id','_x0000_i'+str(1216000+serial))
 for ole in obj.xpath('.//o:OLEObject',namespaces=ns):ole.set('ShapeID','_x0000_i'+str(1216000+serial));ole.set('ObjectID','_'+str(11500002000+serial))
 return run

def prose(t,head=False):
 e=rebuild(old[120] if head else old[121],t)
 return e

def display(key):
 e=E.Element(W+'p');pp=E.SubElement(e,W+'pPr');jc=E.SubElement(pp,W+'jc');jc.set(W+'val','center');E.SubElement(pp,W+'keepLines');sp=E.SubElement(pp,W+'spacing');sp.set(W+'before','20');sp.set(W+'after','20');e.append(mathrun(key));return e

new.append(prose('G. 联合优化问题构建',True))
new.append(prose('缓存配置和 UAV 运动共同决定服务供给与通信条件，任务卸载和 CPU 分配决定执行时延。将全观察期的既有决策汇集为'))
new.append(display('vars'))
new.append(prose('以累计系统综合效用为目标。除另行限定外，各约束对下列索引成立，初始缓存和 UAV 初始位置均为给定场景参数：'))
new.append(display('indices'))
# Compact borderless 3-column layout. Constraint labels are on the right; (38) spans the whole group.
doc=Document();table=doc.add_table(rows=16,cols=3);te=E.fromstring(E.tostring(table._tbl));pr=te.find('w:tblPr',ns)
for child in list(pr):
 if child.tag in [W+'tblStyle',W+'tblW',W+'tblBorders',W+'tblLayout',W+'tblCellMar']:pr.remove(child)
w=E.SubElement(pr,W+'tblW');w.set(W+'w','8320');w.set(W+'type','dxa');layout=E.SubElement(pr,W+'tblLayout');layout.set(W+'type','fixed');borders=E.SubElement(pr,W+'tblBorders')
for tag in ['top','left','bottom','right','insideH','insideV']:
 node=E.SubElement(borders,W+tag);node.set(W+'val','nil')
margins=E.SubElement(pr,W+'tblCellMar')
for tag,val in [('top',15),('bottom',15),('left',0),('right',0)]:
 node=E.SubElement(margins,W+tag);node.set(W+'w',str(val));node.set(W+'type','dxa')
grid=te.find('w:tblGrid',ns)
for child in list(grid):grid.remove(child)
widths=[6800,680,840]
for width in widths:E.SubElement(grid,W+'gridCol').set(W+'w',str(width))
rows=te.findall('w:tr',ns)
for i,row in enumerate(rows):
 rp=E.SubElement(row,W+'trPr');E.SubElement(rp,W+'cantSplit')
 for j,cell in enumerate(row.findall('w:tc',ns)):
  cp=cell.find('w:tcPr',ns);cw=cp.find('w:tcW',ns);cw.set(W+'w',str(widths[j]));cw.set(W+'type','dxa');va=E.SubElement(cp,W+'vAlign');va.set(W+'val','center')
  for c in list(cell):
   if c.tag!=W+'tcPr':cell.remove(c)
  paragraph=E.SubElement(cell,W+'p');pp=E.SubElement(paragraph,W+'pPr');E.SubElement(pp,W+'keepLines');E.SubElement(pp,W+'snapToGrid').set(W+'val','0');sp=E.SubElement(pp,W+'spacing');sp.set(W+'before','0');sp.set(W+'after','0');sp.set(W+'line','240');sp.set(W+'lineRule','auto');jc=E.SubElement(pp,W+'jc');jc.set(W+'val','left' if j==0 else 'right')
  if j==0:
   if i==0:paragraph.append(mathrun('objective'))
   elif i==1:
    rr=E.SubElement(paragraph,W+'r');E.SubElement(rr,W+'t').text='s.t.'
   else:paragraph.append(mathrun('c'+str(i-1)))
  elif j==1 and i>=2:
   rr=E.SubElement(paragraph,W+'r');rpr=E.SubElement(rr,W+'rPr');fonts=E.SubElement(rpr,W+'rFonts');fonts.set(W+'ascii','Times New Roman');fonts.set(W+'eastAsia','宋体');E.SubElement(rpr,W+'sz').set(W+'val','22');E.SubElement(rr,W+'t').text='(C'+str(i-1)+')'
  elif j==2:
   merge=E.SubElement(cp,W+'vMerge');merge.set(W+'val','restart' if i==0 else 'continue')
   if i==0:
    rr=E.SubElement(paragraph,W+'r');rpr=E.SubElement(rr,W+'rPr');E.SubElement(rpr,W+'sz').set(W+'val','22');E.SubElement(rr,W+'t').text='（38）'
new.append(te)
new.append(prose('缓存与 UAV 控制分别按各自事件集合更新，C13 保留缓存未更新时的配置，C14 保持最近一次速度；未更新速度不表示停止移动。位置由初始状态和执行速度确定，移动成本按已发生的运动区间计取。更新时间集合由运行中的触发机制产生，不作为自由决策变量或预先已知的未来计划。'))
new.append(prose('P0 同时包含离散缓存及卸载决策和连续运动及 CPU 分配决策。服务可用性、通信速率、计算时延和非凸安全距离约束使不同时间尺度变量相互耦合，形成具有跨时间尺度耦合的混合整数非线性优化问题。'))
for child in list(body):body.remove(child)
for e in new+[deepcopy(old[-1])]:body.append(e)
# Every existing native equation remains exact; only exterior run borders and prose changed.
canon=lambda e:E.tostring(e,method='c14n',exclusive=True)
a=old[:-1];oldobjs=[canon(o) for el in a for o in el.xpath('.//w:object',namespaces=ns)];newobjs=[canon(o) for el in new[:len(old)-2] for o in el.xpath('.//w:object',namespaces=ns)]
assert oldobjs==newobjs,(len(oldobjs),len(newobjs))
assert not root.xpath('.//w:rPr/w:bdr|.//w:pPr/w:pBdr',namespaces=ns)
assert len(root.xpath('.//w:object',namespaces=ns))==133+17
assert [txt(el) for el in body if re.fullmatch('（\\d+）',txt(el))]==['（'+str(i)+'）' for i in range(1,38)]
assert [txt(cell) for row in rows[2:] for cell in row.findall('w:tc',ns)[1:2]]==['(C'+str(i)+')' for i in range(1,15)]
updates={'word/document.xml':E.tostring(root,xml_declaration=True,encoding='UTF-8',standalone=True),'word/_rels/document.xml.rels':E.tostring(rels,xml_declaration=True,encoding='UTF-8',standalone=True)}
with ZipFile(p/'candidate.docx','w',ZIP_DEFLATED) as out:
 for info in z.infolist():out.writestr(info,updates.get(info.filename,z.read(info.filename)))
 for name,data in extra.items():out.writestr(name,data)
print('Edited prose paragraphs',len(rewrites),'removed duplicate paragraph 119; borders removed',removed,'original MathType objects exact',len(oldobjs),'new G MathType objects',serial)

