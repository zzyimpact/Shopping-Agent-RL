#!/usr/bin/env python3
"""Stage A3.1 WP-A3.1-1: Case-by-case branch-point review ledger (85 failed tasks),
frozen 60-case Production Manifest (40 delta incl. 10 G + 20 alpha), strict governance
verification, 60/60 exact CPU V2.2 prefix replay (`verified_exact == True`), Internal
Case Store, and strictly whitelist-validated Decision Views.

Zero modifications to A1/A2/A3.0/A3.1-Prep native assets or frozen contracts.
"""
from __future__ import annotations

import csv
import gzip
import hashlib
import json
import random
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

REPO_ROOT = Path("/Users/zzy/Desktop/Coding/shop-rl/Shopping-Agent-RL")
ROOT = REPO_ROOT.parent
sys.path.insert(0, str(REPO_ROOT / "src"))

from data.task_governance import DEFAULT_GOVERNANCE_REGISTRY_PATH, assert_sft_v2_task_ids_allowed
from env.teacher_env_client import TeacherEnvClient
from training.sft_v2_replay import replay_to_branch
from training.sft_v2_teacher_views import build_decision_view, build_internal_case_record

GOV_CSV = REPO_ROOT / DEFAULT_GOVERNANCE_REGISTRY_PATH
CATALOG_PATH = ROOT / "mac-mps-direct-grpo-1000-1343/environment/environment-data/catalog-fine-runtime.json"
OUT_ROOT = REPO_ROOT / "experiments/phase2/stage_a3_1"
ENDPOINT = "http://127.0.0.1:56114"
EXPECTED_HARNESS_SHA = "7b12670c359962ca767a8ee61b50f8dba7cd6300b972b5aa4c218036fc14a1d9"


# ---------------------------------------------------------------------------
# 1. Audited 60-Case Production Specification (exact approved quota: 40 delta + 20 alpha)
# Tuple: (task_id, source_tag, config_type, decision_category, branch_type, branch_turn_1based, batch_no, review_rationale, risk_note)
#   batch_no: 1 = Batch-1 Smoke (10 delta incl. 3 G + 5 alpha = 15), 2 = Batch-2 Main (30 delta + 15 alpha = 45)
# ---------------------------------------------------------------------------
SELECTED_60: list[tuple[str, str, str, str, str, int, int, str, str]] = [
    # === Category A: Search List Selection (14 total = 6 delta + 8 alpha; all Prevention at list page T2) ===
    # A - delta (6: 2 in Batch 1, 4 in Batch 2)
    ("544471594666", "a31_prep_150", "teacher_delta", "A_list_selection", "Prevention", 2, 1,
     "首屏可见现货胶钉魔术贴比赛棒球鞋，学生误选碎钉训练鞋；T2列表页接管预防错选。", "low"),
    ("566529515872", "a31_prep_150", "teacher_delta", "A_list_selection", "Prevention", 2, 1,
     "指令明确要求卧式展示柜，学生误选立式单门饮料柜，首屏可见白雪卧式冰柜；T2预防错选。", "low"),
    ("628535675139", "a31_prep_150", "teacher_delta", "A_list_selection", "Prevention", 2, 2,
     "画像近搜鳕鱼肝油软胶囊含DHA维生素AD，学生误选鱼肝油钙丸(VC+钙)；T2预防错选。", "low"),
    ("678092836606", "a31_prep_150", "teacher_delta", "A_list_selection", "Prevention", 2, 2,
     "画像近搜2.5kg桶装海鲜凉拌汁，学生误选480g瓶装；T2列表页预防错选。", "low"),
    ("736503622428", "a31_prep_150", "teacher_delta", "A_list_selection", "Prevention", 2, 2,
     "画像近搜中古复古法式黑边亚麻窗纱，学生误选田园风向日葵棉麻；T2列表页预防错选。", "low"),
    ("846368289986", "a31_prep_150", "teacher_delta", "A_list_selection", "Prevention", 2, 2,
     "指令需孕妇护肤品套装(<=180元，近搜6件套)，学生误选30ml试用装中样；T2预防错选。", "low"),

    # A - alpha (8: 2 in Batch 1, 6 in Batch 2)
    ("796678378832", "a31_prep_150", "teacher_alpha", "A_list_selection", "Prevention", 2, 1,
     "画像近搜三人座清仓手推车，学生误选单人高景观推车；T2单步列表选品预防。", "low"),
    ("854705120393", "a31_prep_150", "teacher_alpha", "A_list_selection", "Prevention", 2, 1,
     "指令明确要求医用级电动洗牙器，学生误选手动物注射冲洗器；T2单步列表选品预防。", "low"),
    ("820005082384", "a31_prep_150", "teacher_alpha", "A_list_selection", "Prevention", 2, 2,
     "画像偏好小熊烧烤火锅无烟电烤锅，首屏可见小熊DKL-C15G1，学生误选无品牌款；T2单步预防。", "low"),
    ("833061971212", "a31_prep_150", "teacher_alpha", "A_list_selection", "Prevention", 2, 2,
     "画像近搜220v吸顶式明装人体存在感应开关，学生误选86型面板；T2单步列表预防。", "low"),
    ("911809033731", "a31_prep_150", "teacher_alpha", "A_list_selection", "Prevention", 2, 2,
     "指令明确要求电动牙齿打磨机(修牙抛光)，学生误选超声波洗牙器；T2单步列表预防。", "low"),
    ("45735876340", "a1_rem18_E1_k1", "teacher_alpha", "A_list_selection", "Prevention", 2, 2,
     "画像近搜北欧风绣花纱帘，学生误选清仓纯白布料；T2单步列表选品预防。", "low"),
    ("638731282826", "a1_rem18_E1_k1", "teacher_alpha", "A_list_selection", "Prevention", 2, 2,
     "画像近搜10kg/20斤装中小型犬成犬粮，学生误选3kg装；T2单步列表预防。", "low"),
    ("925667600591", "a1_rem18_E1_k1", "teacher_alpha", "A_list_selection", "Prevention", 2, 2,
     "指令明确要求1大袋宠物零食(近搜500g牛肉粒)，学生误选罐装磨牙棒；T2单步列表预防。", "low"),

    # === Category B: Item Verification & Wrong-Item Recovery (18 total = 16 delta + 2 alpha; all Recovery at T3) ===
    # B - delta (16: 3 in Batch 1, 13 in Batch 2)
    ("655690812439", "a31_prep_150", "teacher_delta", "B_item_verification_recovery", "Recovery", 3, 1,
     "学生误入小米lot语音按摩仪(缺蓝牙APP智控/遥控器且价格不符)，T3详情页核验后回退恢复。", "low"),
    ("692829827282", "a31_prep_150", "teacher_delta", "B_item_verification_recovery", "Recovery", 3, 1,
     "预算140元左右，学生误入325-338元显卡页；T3识别显著超预算并回退列表选预算内显卡。", "low"),
    ("847112755446", "a31_prep_150", "teacher_delta", "B_item_verification_recovery", "Recovery", 3, 1,
     "近搜冷暖2匹移动小空调，学生误入仅1.5匹单冷款页；T3识别规格不符后回退恢复。", "low"),
    ("851940637066", "a31_prep_150", "teacher_delta", "B_item_verification_recovery", "Recovery", 3, 2,
     "近搜小牛3d打印带功放蓝牙音箱，学生误入无3d打印且音箱/功放拆卖款；T3核验回退恢复。", "low"),
    ("854591050502", "a31_prep_150", "teacher_delta", "B_item_verification_recovery", "Recovery", 3, 2,
     "近搜德国进口LED触控双面伸缩美容镜，学生误入非德国品牌枪灰色款；T3核验回退恢复。", "low"),
    ("916975761100", "a31_prep_150", "teacher_delta", "B_item_verification_recovery", "Recovery", 3, 2,
     "近搜9g旗舰店正品粉底液，学生误入5g气垫BB中小样页；T3核验容量与品类不符后回退恢复。", "low"),
    ("941584092683", "a31_prep_150", "teacher_delta", "B_item_verification_recovery", "Recovery", 3, 2,
     "近搜讯景黑狼12nm RX590，学生误入无讯景黑狼/黑神话标注页；T3详情页核验回退恢复。", "low"),
    ("682413253916", "a1_rem18_E1_k4", "teacher_delta", "B_item_verification_recovery", "Recovery", 3, 2,
     "近搜0.88g直径5mm绿松石加厚直切隔片，学生误入7mm 0.7g页；T3识别尺寸重量不符回退恢复。", "low"),
    ("829821221354", "a1_rem18_E1_k1", "teacher_delta", "B_item_verification_recovery", "Recovery", 3, 2,
     "近搜爱普生790K，学生误入仅730K/630K页；T3详情页核验型号后回退列表恢复。", "low"),
    ("903032084390", "a1_rem18_E0_k1", "teacher_delta", "B_item_verification_recovery", "Recovery", 3, 2,
     "指令要黑白色1200元动感单车(近搜香港包邮高配版)，学生误入无黑白款页；T3识别后回退恢复。", "low"),
    ("906610116335", "a1_rem18_E1_k1", "teacher_delta", "B_item_verification_recovery", "Recovery", 3, 2,
     "指令要绿色户外玩水儿童凉鞋，学生误入不符商品页并在后续循环；T3详情页识别并回退恢复。", "low"),
    ("933013001096", "a1_rem18_E0_k2", "teacher_delta", "B_item_verification_recovery", "Recovery", 3, 2,
     "近搜男童真皮镂空英伦风演出鞋，学生误入女孩软底公主鞋页；T3识别人群款式不符后回退恢复。", "low"),
    ("944402973423", "a1_rem18_E0_k1", "teacher_delta", "B_item_verification_recovery", "Recovery", 3, 2,
     "指令明确要求袋装15本广范pH试纸，学生误入桶装50条9合1鱼缸试纸页；T3识别硬约束冲突回退。", "low"),
    ("684377852981", "a31_prep_150", "teacher_delta", "B_item_verification_recovery", "Recovery", 3, 2,
     "预算15元且近搜15mm单圈崖柏手串，学生误入0.8*108颗长串高价页；T3核验后回退并改写重搜恢复。", "medium_needs_rewrite_after_backtrack"),
    ("890568348442", "a31_prep_150", "teacher_delta", "B_item_verification_recovery", "Recovery", 3, 2,
     "预算7000元近搜3000W 6度电太阳能储能一体机，学生误入2度电DJI Power 2000页；T3核验回退重搜。", "medium_needs_rewrite_after_backtrack"),
    ("936219512648", "a31_prep_150", "teacher_delta", "B_item_verification_recovery", "Recovery", 3, 2,
     "指令要1.88g点钻爱心足金吊坠，学生误入2.1g八宝罗盘吊坠页；T3识别不符后回退并改写重搜恢复。", "medium_needs_rewrite_after_backtrack"),

    # B - alpha (2: 1 in Batch 1, 1 in Batch 2; controlled A-vs-B pairs on unmistakable hard-constraint mismatches)
    ("566529515872", "a31_prep_150", "teacher_alpha", "B_item_verification_recovery", "Recovery", 3, 1,
     "【受控A/B对照】学生已误入立式单门饮料柜页，直接违背显式硬约束'卧式展示柜'；T3单步示范果断识别并< prev。", "controlled_ab_pair"),
    ("854705120393", "a31_prep_150", "teacher_alpha", "B_item_verification_recovery", "Recovery", 3, 2,
     "【受控A/B对照】学生已误入医用手动注射冲洗器页，直接违背显式硬约束'电动洗牙器'；T3单步示范果断< prev。", "controlled_ab_pair"),

    # === Category C: Option & Pre-Purchase Decision (18 total = 8 delta + 10 alpha) ===
    # Internal mix: 6 Prevention + 9 Recovery + 3 Control (authentic, zero fabricated errors)
    # C - delta (8: 2 in Batch 1, 6 in Batch 2)
    ("713828674756", "a31_prep_150", "teacher_delta", "C_pre_purchase_decision", "Prevention", 3, 1,
     "【C-Prevention】到达目标长靴页T3(未选规格)，近搜明确'无内增高'+鞋码37；接管预防误选普通'棕色'并选齐两规格下单。", "low"),
    ("679916681791", "a31_prep_150", "teacher_delta", "C_pre_purchase_decision", "Recovery", 4, 1,
     "【C-Recovery】学生已选'2片装银色'但漏选单值尺寸组'27x27cm'(近搜明确提及)；T4购前恢复补选并下单。", "low"),
    ("670017269000", "a31_prep_150", "teacher_delta", "C_pre_purchase_decision", "Recovery", 6, 2,
     "【C-Recovery】学生已选'黑色花边款'+26码，近搜明确'带蕾丝边装饰'且页面有'黑色公主蕾丝边'；T6购前改选并下单。", "low"),
    ("780172326215", "a31_prep_150", "teacher_delta", "C_pre_purchase_decision", "Recovery", 5, 2,
     "【C-Recovery】学生已选米白色套装但尺码错选32|70c(画像内衣尺码32/70A)；T5购前改选32|70a并下单。", "low"),
    ("892457462390", "a31_prep_150", "teacher_delta", "C_pre_purchase_decision", "Recovery", 5, 2,
     "【C-Recovery】学生已选'小女孩桃乐丝'但错选S码(画像裙装XS)；T5购前改选XS并下单。", "low"),
    ("920110416169", "a31_prep_150", "teacher_delta", "C_pre_purchase_decision", "Recovery", 4, 2,
     "【C-Recovery】指令明确绿色140码T恤，学生仅选140漏选颜色组；T4购前补选拼接短袖【绿色】并下单。", "low"),
    ("748868546863", "a1_rem18_E1_k1", "teacher_delta", "C_pre_purchase_decision", "Control", 7, 2,
     "【C-Control】学生T6已到达目标CRM商品页，T7后陷入24步description<->back to search死循环；T7接管示范停止无效查页、选'企业定制'直接收束。", "low"),
    ("850970553484", "a31_prep_150", "teacher_delta", "C_pre_purchase_decision", "Control", 4, 2,
     "【C-Control】学生T3已正确选中'天水碧万字梅花交领现货'，但T4起陷入27步现货/50天发货往返震荡至超时；T4示范保留正确已选、补选S码果断收束。", "low"),

    # C - alpha (10: 2 in Batch 1, 8 in Batch 2)
    ("640578008369", "a31_prep_150", "teacher_alpha", "C_pre_purchase_decision", "Prevention", 3, 1,
     "【C-Prevention】指令明确要求'同心结'，T3到达目标页后学生误选'领证喜字套餐'；T3单步预防直选'同心结套餐'。", "low"),
    ("911285774084", "a31_prep_150", "teacher_alpha", "C_pre_purchase_decision", "Control", 4, 1,
     "【C-Control】学生已达目标贵州18度黑糯米酒并选'500ml|瓶'，T4却误弃目标退回买错他品；T4单步示范不盲目放弃、补选500ml收束。", "low"),
    ("670076482910", "a31_prep_150", "teacher_alpha", "C_pre_purchase_decision", "Prevention", 3, 2,
     "【C-Prevention】近搜'茶梗茉莉花枕芯 38*60cm'，学生T3误选'全荞麦壳枕芯'；T3单步预防选对规格。", "low"),
    ("845351266666", "a31_prep_150", "teacher_alpha", "C_pre_purchase_decision", "Prevention", 3, 2,
     "【C-Prevention】近搜'40头送40杠子15线盒'，学生T3误选'保修一年送100杠子'；T3单步预防选对规格。", "low"),
    ("932028408149", "a31_prep_150", "teacher_alpha", "C_pre_purchase_decision", "Prevention", 3, 2,
     "【C-Prevention】近搜'30*63.5竖横条设计'，学生T3误选'耳饰格+竖条'；T3单步预防直选'【白色】竖条+横条收纳|30*63.5'。", "low"),
    ("940064890456", "a31_prep_150", "teacher_alpha", "C_pre_purchase_decision", "Prevention", 3, 2,
     "【C-Prevention】近搜'治疗痛风 60粒'，学生T3误选'风湿骨痛丸'；T3单步预防直选'泰国痛风药胶囊中药版【60粒|盒】'。", "low"),
    ("821471904927", "a31_prep_150", "teacher_alpha", "C_pre_purchase_decision", "Recovery", 4, 2,
     "【C-Recovery】近搜'一瓶15ml'，学生T3已选一瓶轻度烟瘾但漏选单值净含量'15ml'；T4单步补选恢复。", "low"),
    ("838094842911", "a31_prep_150", "teacher_alpha", "C_pre_purchase_decision", "Recovery", 4, 2,
     "【C-Recovery】学生T3已选'10ml*3'但漏选单值颜色分类'乳头羊脂膏10ml*3'；T4单步补选恢复。", "low"),
    ("923177525576", "a1_rem18_E1_k2", "teacher_alpha", "C_pre_purchase_decision", "Recovery", 4, 2,
     "【C-Recovery】近搜'75颗装超大颗粒咸蛋黄'，学生T3误选50颗；T4购前单步改选75颗恢复。", "low"),
    ("750274380787", "a1_rem18_E1_k1", "teacher_alpha", "C_pre_purchase_decision", "Recovery", 4, 2,
     "【C-Recovery】近搜'四盒300ml白芸豆黑咖啡'，学生T3已选四盒但漏选单值净含量'300ml'；T4单步补选恢复。", "low"),

    # === Category G: Query Rewrite (10 total = 10 delta + 0 alpha; all Recovery at recall-miss list page T2) ===
    # G - delta (10: 3 in Batch 1, 7 in Batch 2)
    ("576517741931", "a31_prep_150", "teacher_delta", "G_query_rewrite", "Recovery", 2, 1,
     "T1搜索'美的 冷饮机 黑色 制冰 制冰沙'因过窄品牌噪声漏召回双缸雪泥机；T2列表页回退并改写检索闭环。", "low"),
    ("848362503632", "a31_prep_150", "teacher_delta", "G_query_rewrite", "Recovery", 2, 1,
     "T1搜索含错别字'共同堂'+价格词'60元'+品牌噪声漏召回舒筋活络热敷膏；T2列表页改写检索闭环。", "low"),
    ("855447330713", "a31_prep_150", "teacher_delta", "G_query_rewrite", "Recovery", 2, 1,
     "T1搜索'白色手机支架 20元以内'含价格噪声且缺'壁挂式/卫生间'导致漏召回；T2列表页改写检索闭环。", "low"),
    ("633993176369", "a31_prep_150", "teacher_delta", "G_query_rewrite", "Recovery", 2, 2,
     "T1搜索'自然黑 假发片 120元'含价格噪声且缺'一片式/水波纹/蓬松'漏召回；T2列表页改写检索闭环。", "low"),
    ("772941432272", "a31_prep_150", "teacher_delta", "G_query_rewrite", "Recovery", 2, 2,
     "T1搜索'电动牙刷通用软毛替换刷头 45元'含价格噪声且缺'笑容加/缓震mini'漏召回；T2列表页改写检索闭环。", "low"),
    ("855976651365", "a31_prep_150", "teacher_delta", "G_query_rewrite", "Recovery", 2, 2,
     "T1搜索'白色 洁牙仪 350-400'含价格噪声且缺'日本/超声波/牙结石'漏召回；T2列表页改写检索闭环。", "low"),
    ("894808369628", "a31_prep_150", "teacher_delta", "G_query_rewrite", "Recovery", 2, 2,
     "T1搜索'米白色 电动车安全坐椅 90元以内'含价格噪声且缺'雅迪'漏召回；T2列表页改写检索闭环。", "low"),
    ("896951160013", "a31_prep_150", "teacher_delta", "G_query_rewrite", "Recovery", 2, 2,
     "T1搜索'120元 咖啡液'过于宽泛且带价格噪声，缺'水蜜桃 橙子 葡萄 鲜萃'漏召回；T2改写检索闭环。", "low"),
    ("908343721593", "a31_prep_150", "teacher_delta", "G_query_rewrite", "Recovery", 2, 2,
     "T1搜索'美式黑咖啡浓缩咖啡液 隅田川 30元'带品牌与价格噪声漏召回8倍浓缩0糖0脂；T2改写检索闭环。", "low"),
    ("713755553585", "a1_rem18_E1_k2", "teacher_delta", "G_query_rewrite", "Recovery", 2, 2,
     "T1搜索'可折叠移动屏风'过于宽泛，缺'奶茶店/鲜花店/北欧田园/花墙'漏召回；T2改写检索闭环。", "low"),
]

# Explicit exclusion / backup ledger for the remaining 27 tasks in the 85-task supply pool
EXCLUDED_OR_BACKUP_REASONS: dict[str, tuple[str, str]] = {
    "777403444686": ("excluded_reasonable_alternative", "审阅重点点名：学生所选777448240939同样提供2公分厚妇科检查床垫且价近90元，属合理替代品，不可机械判定首点击错误。"),
    "848165450832": ("excluded_reasonable_alternative", "学生所选800244976446同为5元以内2米摩托车耐高温化油器油管，属合理替代品。"),
    "734190698949": ("excluded_reasonable_alternative", "学生所选728600790590与目标同为亿力喷抽吸一体窗帘布艺清洗机且<2000元，型号YL6338未见于指令或画像。"),
    "921086072684": ("excluded_reasonable_alternative", "学生所选623235373981同为20元以内可定制木纹吊顶铝方通，属合理替代品。"),
    "922671883718": ("excluded_reasonable_alternative", "学生所选937222259029同为倍莱鲜富硒高钙益生菌5盒装羊乳粉(~300元)，与目标高度近似。"),
    "917933967973": ("excluded_reasonable_alternative", "学生所选717127916388与目标均为丰田原厂~700元空调压缩机，指令与画像均未限定具体车型。"),
    "850355797348": ("excluded_reasonable_alternative", "学生所选938825852113同为50元出头前置可折叠电动车儿童座椅，属合理替代品。"),
    "931143489453": ("excluded_reasonable_alternative", "学生所选877506366815同为150元左右男士SPF50清爽防晒霜，属合理替代品。"),
    "937078704819": ("excluded_underspecified_option", "指令同时提及'九号小牛电动车'，可见信息无法区分隐藏目标究竟要求九号款还是小牛款。"),
    "923315015224": ("excluded_hidden_option", "手镯圈口(5.6/5.8/6.0)未出现在用户指令或画像中，属无法由学生视角确定的隐藏规格目标。"),
    "721180545138": ("excluded_placeholder_single_val", "未选单值规格组为源库异常占位标签'0lb'(实际1.5kg已选)，不宜作为正式纠偏样本。"),
    "768849704538": ("excluded_placeholder_single_val", "未选单值规格组为无信息占位标签'规格'(实际50条|筒已选)，不宜作为正式纠偏样本。"),
    "801442753182": ("excluded_placeholder_single_val", "未选单值规格组为商家公告'拍前请联系 下单不要勾选号码保护'，非真实商品规格。"),
    "823423171920": ("excluded_ambiguous_option", "24个混杂SKU中'2024新款'与'4G插卡'分属不同选项，存在显著欠定歧义。"),
    "720876013385": ("excluded_artifact_option", "源库将商家免责提示'产品尺寸偏大1.5厘米 安装要预留足够空间'误作规格项并合成入指令。"),
    "927844326864": ("excluded_ambiguous_long_loop", "目标10.1英寸规格未在首页前14项明确呈现且前缀长达25步循环，优先选用更清晰C类案例。"),
    "909912790462": ("excluded_ambiguous_option", "画像'可定制表情包'对应'加钱定制'还是具体表情包图案界限模糊，优先选用更明确C类案例。"),
    "929896341196": ("skipped_already_in_pilot_rev2_1", "该任务已以a1_self_hv_023收录于rev2.1试点母库，本轮避免无意义同题重复。"),
    "931199221793": ("skipped_already_in_pilot_rev2_1", "该任务已以a1_self_hv_019收录于rev2.1试点母库，本轮避免无意义同题重复。"),
    "693457110723": ("backup_reserve_C", "C类有效备选(前缀较长达16步重复搜)，留作同类别替换备份。"),
    "912092693355": ("backup_reserve_C", "C类单值规格组'烘培馅料'漏选备选，留作C类替换备份。"),
    "922823242136": ("backup_reserve_C", "C类单值规格组'4.5g'漏选备选，留作C类替换备份。"),
    "896758670206": ("backup_reserve_A", "A类已召回循环超时备选，留作A类替换备份。"),
    "922511068976": ("backup_reserve_G_or_Control", "T3学生< prev出1599元错包为合理动作，T2/T5可作G类改写备选。"),
    "924708164720": ("backup_reserve_G", "G类移动电源查询改写备选，留作G类替换备份。"),
    "694419041938": ("backup_reserve_G", "A1 E0 29步召回失败备选，留作G类替换备份。"),
}


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    t_all0 = time.monotonic()
    for sub in ("wp1_manifest", "internal_case_store", "decision_views"):
        (OUT_ROOT / sub).mkdir(parents=True, exist_ok=True)

    # Verify exact approved quota before anything else
    assert len(SELECTED_60) == 60
    quota_check = Counter((x[2], x[3]) for x in SELECTED_60)
    expected_quota = {
        ("teacher_delta", "A_list_selection"): 6,
        ("teacher_alpha", "A_list_selection"): 8,
        ("teacher_delta", "B_item_verification_recovery"): 16,
        ("teacher_alpha", "B_item_verification_recovery"): 2,
        ("teacher_delta", "C_pre_purchase_decision"): 8,
        ("teacher_alpha", "C_pre_purchase_decision"): 10,
        ("teacher_delta", "G_query_rewrite"): 10,
    }
    assert dict(quota_check) == expected_quota, f"Quota mismatch: {dict(quota_check)}"
    b1_delta = sum(1 for x in SELECTED_60 if x[6] == 1 and x[2] == "teacher_delta")
    b1_alpha = sum(1 for x in SELECTED_60 if x[6] == 1 and x[2] == "teacher_alpha")
    assert b1_delta == 10 and b1_alpha == 5, f"Batch 1 mismatch: delta={b1_delta}, alpha={b1_alpha}"

    # Load governance registry & catalog
    gov_sha = sha256_file(GOV_CSV)
    with gzip.open(GOV_CSV, "rt", encoding="utf-8") as f:
        gov_by_tid = {r["task_id"]: r for r in csv.DictReader(f)}

    cat_raw = json.loads(CATALOG_PATH.read_text(encoding="utf-8"))
    catalog = {str(p.get("asin") or p.get("product_id") or p.get("id")): p for p in (cat_raw if isinstance(cat_raw, list) else cat_raw.values())}

    # Verify governance ZERO violations & ZERO overlap with A2 20 tasks
    unique_tids = sorted({x[0] for x in SELECTED_60})
    gov_report = assert_sft_v2_task_ids_allowed(
        unique_tids,
        registry_path=GOV_CSV,
        allow_converted_single=False,
        expected_registry_sha256=gov_sha,
    )
    assert gov_report["violation_count"] == 0
    a2_store = json.loads((REPO_ROOT / "experiments/phase2/stage_a2/internal_case_store/cases.json").read_text(encoding="utf-8"))
    a2_tids = {str(c["task_id"]) for c in a2_store["cases"]}
    assert not (set(unique_tids) & a2_tids), f"Unexpected overlap with A2 pilot tasks: {set(unique_tids) & a2_tids}"

    # Load native rollout episodes & turns with file SHA-256 provenance
    trace_sources: dict[str, dict[str, Any]] = {}
    ep_lookup: dict[tuple[str, str], dict[str, Any]] = {}
    turns_lookup: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)

    for sub in ("e1-sft-batch1-120-v2_2", "e1-sft-reserve-30-v2_2"):
        rdir = ROOT / "phase2-stage-a3_1-prep-runs" / sub
        ep_p, tr_p = rdir / "episodes.jsonl", rdir / "turns.jsonl"
        ep_sha, tr_sha = sha256_file(ep_p), sha256_file(tr_p)
        for line in ep_p.read_text(encoding="utf-8").splitlines():
            if line.strip():
                e = json.loads(line)
                tid = str(e["task_id"])
                ep_lookup[("a31_prep_150", tid)] = e
                trace_sources[("a31_prep_150", tid)] = {
                    "episodes_jsonl": str(ep_p),
                    "episodes_sha256": ep_sha,
                    "turns_jsonl": str(tr_p),
                    "turns_sha256": tr_sha,
                }
        for line in tr_p.read_text(encoding="utf-8").splitlines():
            if line.strip():
                t = json.loads(line)
                turns_lookup[("a31_prep_150", str(t["task_id"]))].append(t)

    for lbl, sub in [("E1", "e1-sft-train48-v2_2"), ("E0", "e0-base-train48-v2_2")]:
        rdir = ROOT / "phase2-stage-a1-probe-runs" / sub
        ep_p, tr_p = rdir / "episodes.jsonl", rdir / "turns.jsonl"
        ep_sha, tr_sha = sha256_file(ep_p), sha256_file(tr_p)
        for line in ep_p.read_text(encoding="utf-8").splitlines():
            if line.strip():
                e = json.loads(line)
                src_key = f"a1_rem18_{lbl}_k{int(e['sample_k'])}"
                tid = str(e["task_id"])
                ep_lookup[(src_key, tid)] = e
                trace_sources[(src_key, tid)] = {
                    "episodes_jsonl": str(ep_p),
                    "episodes_sha256": ep_sha,
                    "turns_jsonl": str(tr_p),
                    "turns_sha256": tr_sha,
                }
        for line in tr_p.read_text(encoding="utf-8").splitlines():
            if line.strip():
                t = json.loads(line)
                src_key = f"a1_rem18_{lbl}_k{int(t['sample_k'])}"
                turns_lookup[(src_key, str(t["task_id"]))].append(t)

    # Deterministically shuffle case order within Batch-1 (001..015) and Batch-2 (016..060)
    # so anonymous case IDs carry ZERO side-channel hint about category or config!
    rng = random.Random(2026121831)
    b1_items = [x for x in SELECTED_60 if x[6] == 1]
    b2_items = [x for x in SELECTED_60 if x[6] == 2]
    rng.shuffle(b1_items)
    rng.shuffle(b2_items)
    ordered_60 = b1_items + b2_items

    client = TeacherEnvClient(ENDPOINT, timeout=60.0, expected_protocol_version="v2")

    manifest_entries: list[dict[str, Any]] = []
    internal_cases: list[dict[str, Any]] = []
    replay_records: list[dict[str, Any]] = []

    for idx, (tid, src_tag, cfg_type, cat, btype, bturn, batch_no, rationale, risk_note) in enumerate(ordered_60, 1):
        anon_id = f"case_a31_{idx:03d}"
        ep = ep_lookup[(src_tag, tid)]
        trs = sorted(turns_lookup[(src_tag, tid)], key=lambda x: int(x["turn"]))
        assert 1 <= bturn <= len(trs), f"Invalid branch turn {bturn} for {tid} (len={len(trs)})"

        prefix_trs = trs[: bturn - 1]
        branch_tr = trs[bturn - 1]
        prefix_raws = [str(t["raw_model_response"]) for t in prefix_trs]

        exp_native = [
            {
                "turn": int(t["turn"]),
                "raw_model_response": t["raw_model_response"],
                "executed_action": t["executed_action"],
                "action_valid": t["action_valid"],
                "sent_to_env": t["sent_to_env"],
                "harness_intervention": t["harness_intervention"],
                "policy_observation_sent": t["policy_observation_sent"],
                "available_actions": t["available_actions"],
                "tracker_state_snapshot": t.get("tracker_state_snapshot"),
            }
            for t in prefix_trs
        ]
        exp_branch = {
            "policy_observation_sent": branch_tr["policy_observation_sent"],
            "available_actions": branch_tr["available_actions"],
            "env_seed": int(ep["env_seed"]),
            "turn_1based": bturn,
        }

        t0 = time.monotonic()
        ver, _ = replay_to_branch(
            client=client,
            task_id=tid,
            scenario="single_persona",
            prefix_raw_responses=prefix_raws,
            expected_native_turns=exp_native,
            expected_branch_turn_record=exp_branch,
            expected_harness_config_sha256=EXPECTED_HARNESS_SHA,
            expected_env_seed=int(ep["env_seed"]),
            harness_preset="v2_default",
            env_seed=int(ep["env_seed"]),
            keep_session_open=False,
            replay_mode="raw_responses",
        )
        replay_s = round(time.monotonic() - t0, 3)

        replay_records.append({
            "anon_case_id": anon_id,
            "task_id": tid,
            "source_tag": src_tag,
            "config_type": cfg_type,
            "decision_category": cat,
            "branch_type": btype,
            "branch_turn_1based": bturn,
            "batch_no": batch_no,
            "verified_exact": bool(ver.verified_exact),
            "verification_status": ver.verification_status,
            "verified_fields": ver.verified_fields,
            "unverifiable_fields": ver.unverifiable_fields,
            "diffs_count": len(ver.diffs),
            "error": ver.error,
            "replay_s": replay_s,
        })
        if not ver.verified_exact or ver.verification_status != "verified_exact":
            raise RuntimeError(
                f"FAIL-CLOSED: Exact prefix replay failed on {anon_id} (tid={tid}, turn={bturn}): "
                f"status={ver.verification_status}, err={ver.error}, diffs={ver.to_summary_dict()['diffs']}"
            )

        g = gov_by_tid[tid]
        prod = catalog.get(tid, {})
        src_prov = trace_sources[(src_tag, tid)]
        source_cand_id = f"a31_{tid}_t{bturn}_{'d' if cfg_type == 'teacher_delta' else 'a'}"
        lineage_id = f"lin_a31_{anon_id}_{tid}_t{bturn}"

        icase = build_internal_case_record(
            anon_case_id=anon_id,
            source_candidate_id=source_cand_id,
            task_id=tid,
            scenario="single_persona",
            governance_role=g["governance_role"],
            governance_registry_sha256=gov_sha,
            prefix_model=str(ep.get("model_label", "E1")),
            sample_k=int(ep.get("sample_k", 1)),
            env_seed=int(ep["env_seed"]),
            sampling_seed=int(ep["sampling_seed"]),
            harness_version=ver.harness_version,
            harness_config_sha256=ver.harness_config_sha256,
            branch_turn_1based=bturn,
            decision_stage=cat,
            review_category=btype,
            review_rationale=rationale,
            prefix_raw_responses=prefix_raws,
            prefix_messages_verified=ver.messages_at_branch,
            current_observation_sent=ver.branch_observation_sent,
            current_available_actions=ver.branch_available_actions,
            student_original_response_at_branch=str(branch_tr["raw_model_response"]),
            student_original_action_at_branch=branch_tr.get("executed_action") or branch_tr.get("raw_extracted_action"),
            student_original_terminal_status=ep.get("status"),
            student_original_terminal_purchase=ep.get("terminal_purchase"),
            student_original_reward_metrics=ep.get("reward_metrics"),
            target_catalog_info={
                "asin": tid,
                "title": prod.get("name") or prod.get("title"),
                "pricing": prod.get("pricing") or prod.get("price"),
                "domain_zh": g["domain_zh"],
                "category": g["category"],
            },
            prefix_local_interventions=sum(1 for t in prefix_trs if not t.get("sent_to_env")),
            planned_configs=[cfg_type],
            prefix_turns_verified=[t.to_dict() for t in ver.replayed_turns],
            branch_tracker_snapshot=ver.branch_tracker_snapshot,
        )
        # Attach extra Stage A3.1 provenance strictly inside Internal Case Store (never in Decision View)
        icase["source_tag"] = src_tag
        icase["source_pool"] = g["governance_role"]
        icase["sft_pool"] = g["sft_pool"]
        icase["title_cluster_id"] = g["title_cluster_id"]
        icase["batch_no"] = batch_no
        icase["source_lineage_id"] = lineage_id
        icase["risk_note"] = risk_note
        internal_cases.append(icase)

        # Build & strictly validate Decision View (zero task_id metadata, strict whitelist!)
        max_t_steps = 1 if cfg_type == "teacher_alpha" else 10
        dec_mode = "alpha_single_step" if cfg_type == "teacher_alpha" else "delta_multi_turn"
        dview = build_decision_view(
            icase,
            decision_mode=dec_mode,
            max_teacher_steps=max_t_steps,
            max_total_turns=30,
        )
        dview_path = OUT_ROOT / "decision_views" / f"{anon_id}.json"
        dview_path.write_text(json.dumps(dview, ensure_ascii=False, indent=2), encoding="utf-8")

        manifest_entries.append({
            "anon_case_id": anon_id,
            "batch_no": batch_no,
            "config_type": cfg_type,
            "decision_category": cat,
            "branch_type": btype,
            "task_id": tid,
            "governance_role": g["governance_role"],
            "sft_pool": g["sft_pool"],
            "in_frozen_sft": g["in_frozen_sft"] == "True",
            "domain_zh": g["domain_zh"],
            "title_cluster_id": g["title_cluster_id"],
            "source_tag": src_tag,
            "prefix_model": str(ep.get("model_label", "E1")),
            "sample_k": int(ep.get("sample_k", 1)),
            "source_episodes_jsonl": src_prov["episodes_jsonl"],
            "source_episodes_sha256": src_prov["episodes_sha256"],
            "source_turns_jsonl": src_prov["turns_jsonl"],
            "source_turns_sha256": src_prov["turns_sha256"],
            "branch_turn_1based": bturn,
            "prefix_turns_count": len(prefix_raws),
            "student_original_action_at_branch": branch_tr.get("executed_action") or branch_tr.get("raw_extracted_action"),
            "review_rationale": rationale,
            "risk_note": risk_note,
            "source_lineage_id": lineage_id,
            "env_seed": int(ep["env_seed"]),
            "sampling_seed": int(ep["sampling_seed"]),
            "harness_version": ver.harness_version,
            "harness_config_sha256": ver.harness_config_sha256,
            "env_protocol_version": "v2",
            "max_teacher_steps": max_t_steps,
            "replay_verified_exact": True,
            "decision_view_path": str(dview_path.relative_to(REPO_ROOT)),
            "decision_view_sha256": sha256_file(dview_path),
        })

    # Write Internal Case Store (strictly internal; never exposed to Teacher)
    store_path = OUT_ROOT / "internal_case_store/cases.json"
    store_path.write_text(
        json.dumps(
            {
                "schema_version": "stage-a3_1-internal-case-store-v1",
                "generated_at": time.strftime("%Y-%m-%d %H:%M:%S CST"),
                "governance_registry_sha256": gov_sha,
                "total_cases": len(internal_cases),
                "cases": internal_cases,
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )

    # Write Frozen Production Manifest (60 cases)
    manifest_obj = {
        "schema_version": "stage-a3_1-production-manifest-v1",
        "frozen_at": time.strftime("%Y-%m-%d %H:%M:%S CST"),
        "governance_registry_sha256": gov_sha,
        "governance_violation_count": gov_report["violation_count"],
        "total_cases": len(manifest_entries),
        "unique_tasks": len(unique_tids),
        "deliberate_ab_overlap_tasks": [tid for tid, c in Counter(x[0] for x in SELECTED_60).items() if c > 1],
        "quota_by_config_and_category": {f"{k[0]}::{k[1]}": v for k, v in sorted(quota_check.items())},
        "counts_by_branch_type": dict(Counter(e["branch_type"] for e in manifest_entries)),
        "counts_by_category_and_branch_type": {
            f"{k[0]}::{k[1]}": v for k, v in sorted(Counter((e["decision_category"], e["branch_type"]) for e in manifest_entries).items())
        },
        "counts_by_batch": {
            "batch1_smoke": dict(Counter(e["config_type"] for e in manifest_entries if e["batch_no"] == 1)),
            "batch2_main": dict(Counter(e["config_type"] for e in manifest_entries if e["batch_no"] == 2)),
        },
        "counts_by_source": dict(Counter("a31_prep_150" if e["source_tag"] == "a31_prep_150" else "a1_rem18" for e in manifest_entries)),
        "all_60_replay_verified_exact": all(r["verified_exact"] for r in replay_records),
        "cases": manifest_entries,
    }
    (OUT_ROOT / "wp1_manifest/production_manifest_60.json").write_text(
        json.dumps(manifest_obj, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    # Write 85-task branch review ledger
    dossier_85 = json.loads(
        Path("/Users/zzy/.gemini/antigravity/brain/ef1b7573-df03-45fc-9842-e57c2f3f1ff6/scratch/wp_a31_85_failed_dossier.json").read_text(encoding="utf-8")
    )
    sel_by_tid: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for e in manifest_entries:
        sel_by_tid[e["task_id"]].append(e)

    ledger_85_rows = []
    for item in dossier_85:
        tid = item["task_id"]
        if tid in sel_by_tid:
            ledger_85_rows.append({
                "task_id": tid,
                "source": item["source"],
                "fail_mechanism": item["fail_mechanism"],
                "review_disposition": "selected_for_production",
                "selected_cases": [
                    {
                        "anon_case_id": e["anon_case_id"],
                        "config_type": e["config_type"],
                        "decision_category": e["decision_category"],
                        "branch_type": e["branch_type"],
                        "branch_turn_1based": e["branch_turn_1based"],
                        "review_rationale": e["review_rationale"],
                    }
                    for e in sel_by_tid[tid]
                ],
            })
        else:
            disp, reason = EXCLUDED_OR_BACKUP_REASONS.get(tid, ("backup_unselected", "同类别名额已满，留作未选中备选。"))
            ledger_85_rows.append({
                "task_id": tid,
                "source": item["source"],
                "fail_mechanism": item["fail_mechanism"],
                "review_disposition": disp,
                "reason": reason,
            })

    ledger_85 = {
        "schema_version": "stage-a3_1-branch-review-ledger-85-v1",
        "generated_at": time.strftime("%Y-%m-%d %H:%M:%S CST"),
        "total_supply_failed_tasks": len(ledger_85_rows),
        "disposition_counts": dict(Counter(r["review_disposition"] for r in ledger_85_rows)),
        "selected_unique_tasks": len(sel_by_tid),
        "selected_total_production_cases": len(manifest_entries),
        "rows": ledger_85_rows,
    }
    (OUT_ROOT / "wp1_manifest/branch_review_ledger_85.json").write_text(
        json.dumps(ledger_85, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    # Write 60/60 exact replay verification report
    replay_out = {
        "schema_version": "stage-a3_1-prefix-60-replay-verification-v1",
        "generated_at": time.strftime("%Y-%m-%d %H:%M:%S CST"),
        "endpoint": ENDPOINT,
        "total_cases": len(replay_records),
        "verified_exact_count": sum(1 for r in replay_records if r["verified_exact"]),
        "total_replay_wall_s": round(time.monotonic() - t_all0, 3),
        "records": replay_records,
    }
    (OUT_ROOT / "wp1_manifest/prefix_60_replay_verification.json").write_text(
        json.dumps(replay_out, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    print("WP-A3.1-1 COMPLETED CLEANLY!")
    print(f"Selected: {len(manifest_entries)} cases across {len(unique_tids)} unique tasks (0 governance violations)")
    print(f"Exact CPU replay: {replay_out['verified_exact_count']}/{len(replay_records)} verified_exact in {replay_out['total_replay_wall_s']}s")
    print("Dispositions across 85 supply tasks:", json.dumps(ledger_85["disposition_counts"], ensure_ascii=False))
    print("Category x BranchType:", json.dumps(manifest_obj["counts_by_category_and_branch_type"], ensure_ascii=False))
    print("Batch-1 smoke cases (15):", [(e["anon_case_id"], e["config_type"], e["decision_category"], e["branch_type"]) for e in manifest_entries if e["batch_no"] == 1])


if __name__ == "__main__":
    main()
