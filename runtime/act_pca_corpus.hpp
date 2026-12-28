#pragma once

// Self-contained 100% AGPL-3.0-compatible real-text multi-domain Act-PCA calibration corpus (~280 KiB UTF-8).
// Sources (zero CC-BY-SA 3.0, zero GFDL, zero GPL-2.0-only, zero th/my/bo OOD test languages):
//   - Public Domain prose (headers/footers stripped, EU+US 70y pma clean): Shakespeare, Wilde,
//     Chekhov (tr. Constance Garnett, d.1946), Darwin, Franklin, Adam Smith, Mark Twain, Conan Doyle,
//     Austen, Melville, Hippocrates.
//   - PSF-2.0 Python stdlib snippets, AGPL-3.0 faf code/docs/diffs (excl. AGENTS.md & E1-E11 target files).
//   - 0BSD/PD xz format docs (/usr/share/doc/xz/), MIT cpp-httplib excerpt, JSON/TOML/CSV/LaTeX.
//   - MIT-licensed modern multilingual docs (fastapi/fastapi + microsoft/Web-Dev-For-Beginners):
//     ~13 KiB each for zh, ja, ko, ru, ar (plus compact EU/HI/EL/HE/TH sample lines paired with ASCII digits).
// Verified 0 word 8-gram overlap against wiki.test.raw (WT2-4K), AGENTS.md (P1-P6), bench_agentic_tools.py (E1-E11),
// and 0 char 24-gram overlap against all 9 held-out ml_test/*.txt files.

#include <cstddef>

namespace faf::act_pca_corpus {

inline constexpr const char *kCalibrationDocs[] = {
    R"FAF_CAL({{SYS_O}}You are a careful systems engineering assistant. Inspect files before editing and answer concisely.{{SYS_C}}{{USR_O}}Investigate why HTTP session cookies expire prematurely after a password update in src/auth/session.js and run the targeted tests.{{USR_C}}{{AST_O}}{{THK_O}}Let's read lines 1 to 120 of src/auth/session.js with nl and sed, and check recent commits.{{THK_C}}{{TC_O}}bash{{TC_ARGS}}{"command": "nl -ba src/auth/session.js | sed -n '1,120p' && git log -n 5 --oneline"}{{TC_C}}{{END}}{{TR_O}}     1	'use strict';
     2	const crypto = require('crypto');
    18	async function rotateSession(req, uid) {
    19	  const prevMaxAge = req.session.cookie.maxAge;
    20	  await new Promise((res, rej) => req.session.regenerate(e => e ? rej(e) : res()));
    21	  req.session.uid = uid;
    22	  if (prevMaxAge) req.session.cookie.maxAge = prevMaxAge;
    23	}
a1b2c3d fix(api): validate pagination bounds (0..1000)
e4f5a6b feat(cache): evict expired entries in batches of 256
{{TR_C}}{{AST_O}}{{THK_O}}Lines 18-23 preserve maxAge. Check src/auth/login.js and src/controllers/account.js with sed and grep.{{THK_C}}{{TC_O}}bash{{TC_ARGS}}{"command": "sed -n '200,320p' src/controllers/account.js && grep -rn 'regenerate' src/ | head -n 40"}{{TC_C}}{{TC_O}}read_file{{TC_ARGS}}{"path": "config/default.json", "start": 1, "end": 80}{{TC_C}}{{END}}{{TR_O}}src/auth/login.js:89:    req.session.regenerate(cb);
{{TR_C}}{{TR_O}}{"port": 4567, "cookie": {"httpOnly": true, "sameSite": "Lax", "maxAge": 1209600000}}
{{TR_C}}{{AST_O}}{{THK_O}}Patch src/auth/login.js:89 to save and restore cookie.maxAge, then run the unit test suite.{{THK_C}}{{TC_O}}edit_file{{TC_ARGS}}{"path": "src/auth/login.js", "old": "req.session.regenerate(cb);", "new": "const savedAge = req.session.cookie.maxAge;\nreq.session.regenerate((err) => { if (!err && savedAge) req.session.cookie.maxAge = savedAge; cb(err); });"}{{TC_C}}{{END}}{{TR_O}}Updated src/auth/login.js (+4 -1 lines).{{TR_C}}{{AST_O}}{{THK_O}}Run targeted mocha test and git diff --stat.{{THK_C}}{{TC_O}}bash{{TC_ARGS}}{"command": "npm test -- --grep 'password update' && git diff --stat"}{{TC_C}}{{END}}{{TR_O}}  2 passing (64ms)
 src/auth/login.js | 5 ++++-
{{TR_C}}{{AST_O}}Fixed session rotation in `src/auth/login.js` by preserving `cookie.maxAge` across `req.session.regenerate(...)`. Both tests pass (64ms).{{END}})FAF_CAL",
    R"FAF_CAL({{USR_O}}Проанализируй метрики и конфигурацию сервиса, проверь пороги 80, 100, 256, 512, 1024, 3072.{{USR_C}}{{AST_O}}Ниже приведена сводка замеров задержек и пропускной способности за последние 24 часа:
| Узел | Слоты | Контекст | p50 (мс) | p95 (мс) | p99 (мс) | Ток/с | Ошибки |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| gpu-01 | 1 | 4096 | 12.4 | 18.7 | 24.1 | 80.5 | 0 |
| gpu-01 | 4 | 32768 | 28.9 | 64.3 | 112.0 | 189.2 | 0 |
| gpu-02 | 2 | 16384 | 19.3 | 31.8 | 45.6 | 100.4 | 1 |
В конфигурации указаны лимиты `chunk = 4096`, `chunk-shared = 512`, `max_tokens = 32768`, `top_k = 20`, `min_p = 0.005`, `temperature = 0.6`. При чтении строк через `sed -n '1,100p;240,310p'` и `nl -ba` все номера остаются строго в ASCII: 0, 1, 2, 10, 42, 80, 95, 100, 128, 256, 512, 1000, 1024, 2048, 4096. Русский текст про театр, кино, актёров, пьесы, историю науки, астрономию, медицину, право, экономику и повседневные задачи использует широкий пласт лексики.{{END}})FAF_CAL",
    R"FAF_CAL({{USR_O}}Format multilingual inventory and telemetry summaries while preserving exact ASCII numbers (80, 100, 256, 512, 1024, 2048, 4096).{{USR_C}}{{AST_O}}中文(简体)：2026年12月服务器监控报告：节点A1处理了 80 个并发请求，平均延迟 100 ms，缓存命中率 94.5%，内存占用 512 MiB，窗口大小 4096 token。电影节共展映 128 部作品，来自 32 个国家的导演与演员参加了 16 场圆桌讨论。
中文(繁體)：編譯器優化測試在 1024 個函式與 2048 個迴圈上減少了 15.8% 的溢位，並於 256 筆歷史資料中保持 100% 結果一致。
日本語：2026年の性能評価では、処理速度 80 tok/s、応答時間 100 ms、バッチサイズ 16、コンテキスト長 32768、最大出力 4096 を記録しました。舞台演劇の公演回数は年間 240 回、観客数は延べ 12000 名に達した。
한국어：2026년 4분기 벤치마크에서 처리량 100 tok/s, 지연시간 80 ms, 캐시 크기 1024 MiB, 슬롯 수 4, 오류율 0.00%를 확인했습니다. 연극과 영화 64편의 대본 및 무대 조명을 12주 동안 분석했다.
العربية: أظهرت قياسات الأداء لعام 2026 سرعة 80 رمزاً/ثانية، وزمن استجابة 100 مللي ثانية، وحجم نافذة 4096، وذاكرة مؤقتة 512 ميجابايت، ونسبة خطأ 0.00%. شملت قاعدة البيانات 1024 مقالاً تاريخياً و256 تقريراً علمياً و100 مراجعة سينمائية.
हिन्दी: वर्ष 2026 के परीक्षण में गति 80 टोकन/सेकंड, विलंबता 100 मिलीसेकंड, बैच आकार 16, संदर्भ सीमा 32768 और त्रुटि दर 0.00% रही। संग्रहालय में 100 ऐतिहासिक चित्र, 80 पांडुलिपियाँ और 512 दुर्लभ पुस्तकें सुरक्षित हैं।
Ελληνικά: Τα αποτελέσματα του 2026 κατέγραψαν 80 tok/s, καθυστέρηση 100 ms, μνήμη 2048 MiB, παράθυρο 4096 και ποσοστό επιτυχίας 99.8%. Το φεστιβάλ παρουσίασε 128 ταινίες και 48 θεατρικές παραστάσεις.
עברית: במדידות 2026 נרשמו קצב של 80 אסימונים/שנייה, שיהוי 100 מ"ש, נפח מטמון 1024 MiB, ודיוק של 100% ב-512 בדיקות.
ไทย: การทดสอบปี 2026 ได้ความเร็ว 80 โทเค็น/วินาที ความหน่วง 100 มิลลิวินาที หน่วยความจำ 2048 MiB และข้อผิดพลาด 0 จาก 1000 รายการ.
Deutsch: Im Jahr 2026 verarbeitete Cluster B2 insgesamt 1024 Aufgaben in 80 Sekunden bei 100 MiB Cache und 0 Fehlern.
Français: En 2026, le nœud C3 a traité 512 requêtes avec 80 ms de latence médiane, 100 ms au p95 et 4096 jetons.
Español: Durante 2026, el servidor D4 alcanzó 80 tokens/s, 100 ms de latencia, 2048 bloques y 99.98% de disponibilidad.
Italiano: Nel 2026 il sistema E5 ha gestito 256 sessioni con ritardo medio di 80 ms, soglia 100 ms e 1024 MiB.
Português: Em 2026, o servidor F6 manteve 80 tok/s, 100 ms de latência, janela de 32768 e 0.00% de erro.
Polski: W 2026 roku węzeł G7 obsłużył 4096 połączeń przy opóźnieniu 80 ms, limicie 100 ms i 512 stronach pamięci.
┌──────┬────────┬──────────┐
│ Node │ Status │ Lat (ms) │
├──────┼────────┼──────────┤
│ DB01 │ OK ✓   │    12.40 │
│ GP02 │ BUSY   │    48.95 │
└──────┴────────┴──────────┘ α≠β ⇒ ∞ ⊥ ∈ ℂ ≈ ≤ ≥ ± × ÷
```json
{"year": 2026, "rate": 80, "limit": 100, "window": 4096, "lines": "1,100p", "pages": [256, 512, 1024, 2048], "ok": true}
```
```toml
[server]
host = "127.0.0.1"
port = 8080
slots = 4
chunk = 4096
chunk_shared = 512

[sampling]
temperature = 0.6
top_p = 1.0
top_k = 20
min_p = 0.005
```
```csv
ts,node,slots,ctx,ttft_ms,itl_p95_ms,tps,err
2026-12-22T10:00:00Z,n1,1,4096,112.4,14.2,80.1,0
2026-12-22T10:05:00Z,n1,2,8192,168.9,22.8,100.6,0
2026-12-22T10:10:00Z,n1,4,16384,312.5,48.1,164.3,0
```
Equations: $E = mc^2$, $\sum_{i=1}^{n} x_i^2 \le \|x\|_2^2$, $\hat{f}(\xi) = \int_{-\infty}^{\infty} f(x) e^{-i\xi x} dx$, $\nabla \cdot \mathbf{B} = 0$.{{END}})FAF_CAL",
    R"FAF_CAL({{USR_O}}Write a modern overview of independent film, television broadcasting, stage acting, and streaming production.{{USR_C}}{{AST_O}}Modern television drama and independent film rely on compact camera crews, digital cinema sensors, high-dynamic-range color grading, and synchronized multi-track audio editing. Actors moving between repertory stage plays, live television broadcasts, and international feature films adapt vocal projection, blocking, and subtle facial expressions to the distance of the lens or theater balcony. Showrunners coordinate writers' rooms, casting directors, stunt coordinators, location scouts, costume designers, and visual-effects supervisors while maintaining continuity across ten-episode seasons. Film festivals premiere documentaries, short animations, historical dramas, and thrillers before distributors negotiate theatrical release windows, airline licensing, and subscription streaming rights. Critics compare cinematography, screenplay pacing, musical scores, supporting performances, and editorial restraint when reviewing new releases for radio, print magazines, and online publications.{{END}})FAF_CAL",
    R"FAF_CAL({{USR_O}}Summarize twentieth-century advances in antibiotics, vaccines, medical imaging, aviation, and satellite navigation.{{USR_C}}{{AST_O}}The discovery of penicillin and broad-spectrum antibiotics transformed bacterial infections, surgical recovery, childbirth safety, and intensive care medicine during the twentieth century. Modern hospitals pair targeted antimicrobial stewardship with rapid PCR diagnostics, monoclonal antibodies, mRNA vaccines, magnetic resonance imaging, computed tomography scanners, and minimally invasive endoscopic procedures. In commercial aviation, swept-wing jet aircraft, high-bypass turbofan engines, pressurized cabins, fly-by-wire avionics, weather radar, and automated air-traffic control corridors lowered accident rates while connecting continents in hours. Low-Earth and medium-Earth orbit satellites support global positioning receivers, maritime distress beacons, live television uplinks, hurricane tracking, crop-moisture mapping, and disaster-response broadband links across remote mountain and island communities.{{END}})FAF_CAL",
    R"FAF_CAL({{USR_O}}Describe modern sports broadcasting, championship logistics, urban transit, renewable power, and everyday household tech.{{USR_C}}{{AST_O}}Major championship tournaments combine stadium security, broadcast trucks, slow-motion replay rigs, electronic line-calling cameras, wireless athlete telemetry, and multilingual commentary feeds reaching millions of television and mobile viewers simultaneously. In cities, electric commuter trains, articulated buses, protected bike lanes, contactless fare cards, and real-time departure displays help residents commute reliably without congestion. Regional power grids integrate rooftop solar panels, offshore wind farms, battery energy storage stations, smart thermostats, and heat pumps to stabilize peak evening demand during winter cold snaps and summer heat waves. Everyday life blends grocery delivery apps, digital boarding passes, wireless headphones, contactless bank cards, video calls with relatives abroad, home espresso grinders, induction cooktops, and neighborhood farmers' markets selling fresh sourdough bread, heirloom tomatoes, cheese, and roasted coffee.{{END}})FAF_CAL",
    R"FAF_CAL({{USR_O}}Cover modern journalism, courtroom reporting, corporate finance, supply-chain logistics, and consumer electronics repair.{{USR_C}}{{AST_O}}Investigative journalists verify public records, court filings, satellite imagery, corporate registries, customs manifests, and on-the-record interviews before publishing long-form reports with fact-checking annotations and editorial corrections. Quarterly earnings calls review revenue growth, operating margins, capital expenditures, cash flow, inventory turnover, debt maturities, foreign-exchange headwinds, and guidance for retail, healthcare, cloud infrastructure, and consumer hardware divisions. Freight forwarders track ocean containers, rail intermodal transfers, customs inspections, cold-chain temperature loggers, and last-mile parcel couriers across global ports and regional fulfillment warehouses. Right-to-repair guides help technicians replace swollen laptop batteries, cracked OLED phone displays, worn keyboard switches, clogged cooling fans, and loose USB-C charging ports using precision screwdrivers, suction cups, ESD mats, and modular replacement parts.{{END}})FAF_CAL",
    R"FAF_CAL({{USR_O}}Read and briefly summarize the following public-domain literary excerpt.{{USR_C}}{{AST_O}}PREFACE.

[Illustration]


_Walt Whitman has somewhere a fine and just distinction between “loving
by allowance” and “loving with personal love.” This distinction applies
to books as well as to men and women; and in the case of the not very
numerous authors who are the objects of the personal affection, it
brings a curious consequence with it. There is much more difference as
to their best work than in the case of those others who are loved “by
allowance” by convention, and because it is felt to be the right and
proper thing to love them. And in the sect--fairly large and yet
unusually choice--of Austenians or Janites, there would probably be
found partisans of the claim to primacy of almost every one of the
novels. To some the delightful freshness and humour of_ Northanger
Abbey, _its completeness, finish, and_ entrain, _obscure the undoubted
critical facts that its scale is small, and its scheme, after all, that
of burlesque or parody, a kind in which the first rank is reached with
difficulty._ Persuasion, _relatively faint in tone, and not enthralling
in interest, has devotees who exalt above all the others its exquisite
delicacy and keeping. The catastrophe of_ Mansfield Park _is admittedly
theatrical, the hero and heroine are insipid, and the author has almost
wickedly destroyed all romantic interest by expressly admitting that
Edmund only took Fanny because Mary shocked him, and that Fanny might
very likely have taken Crawford if he had been a little more assiduous;
yet the matchless rehearsal-scenes and the characters of Mrs. Norris and
others have secured, I believe, a considerable party for it._ Sense and
Sensibility _has perhaps the fewest out-and-out admirers; but it does
not want them._

_I suppose, however, that the majority of at least competent votes
would, all things considered, be divided between_ Emma _and the present
book; and perhaps the vulgar verdict (if indeed a fondness for Miss
Austen be not of itself a patent of exemption from any possible charge
of vulgarity) would go for_ Emma. _It is the larger, the more varied, the
more popular; the author had by the time of its composition seen rather
more of the world, and had improved her general, though not her most
peculiar and characteristic dialogue; such figures as Miss Bates, as the
Eltons, cannot but unite the suffrages of everybody. On the other hand,
I, for my part, declare for_ Pride and Prejudice _unhesitatingly. It
seems to me the most perfect, the most characteristic, the most
eminently quintessential of its author’s works; and for this contention{{END}})FAF_CAL",
    R"FAF_CAL({{USR_O}}Read and briefly summarize the following public-domain literary excerpt.{{USR_C}}{{AST_O}}_This Swiftian quality appears in the present novel as it appears
nowhere else in the character of the immortal, the ineffable Mr.
Collins. Mr. Collins is really_ great; _far greater than anything Addison
ever did, almost great enough for Fielding or for Swift himself. It has
been said that no one ever was like him. But in the first place,_ he
_was like him; he is there--alive, imperishable, more real than hundreds
of prime ministers and archbishops, of “metals, semi-metals, and
distinguished philosophers.” In the second place, it is rash, I think,
to conclude that an actual Mr. Collins was impossible or non-existent at
the end of the eighteenth century. It is very interesting that we
possess, in this same gallery, what may be called a spoiled first
draught, or an unsuccessful study of him, in John Dashwood. The
formality, the under-breeding, the meanness, are there; but the portrait
is only half alive, and is felt to be even a little unnatural. Mr.
Collins is perfectly natural, and perfectly alive. In fact, for all the
“miniature,” there is something gigantic in the way in which a certain
side, and more than one, of humanity, and especially eighteenth-century
humanity, its Philistinism, its well-meaning but hide-bound morality,
its formal pettiness, its grovelling respect for rank, its materialism,
its selfishness, receives exhibition. I will not admit that one speech
or one action of this inestimable man is incapable of being reconciled
with reality, and I should not wonder if many of these words and actions
are historically true._

_But the greatness of Mr. Collins could not have been so satisfactorily
exhibited if his creatress had not adjusted so artfully to him the
figures of Mr. Bennet and of Lady Catherine de Bourgh. The latter, like
Mr. Collins himself, has been charged with exaggeration. There is,
perhaps, a very faint shade of colour for the charge; but it seems to me
very faint indeed. Even now I do not think that it would be impossible
to find persons, especially female persons, not necessarily of noble
birth, as overbearing, as self-centred, as neglectful of good manners,
as Lady Catherine. A hundred years ago, an earl’s daughter, the Lady
Powerful (if not exactly Bountiful) of an out-of-the-way country parish,
rich, long out of marital authority, and so forth, had opportunities of
developing these agreeable characteristics which seldom present
themselves now. As for Mr. Bennet, Miss Austen, and Mr. Darcy, and even
Miss Elizabeth herself, were, I am inclined to think, rather hard on him{{END}})FAF_CAL",
    R"FAF_CAL({{USR_O}}Read and briefly summarize the following public-domain literary excerpt.{{USR_C}}{{AST_O}}Heading to List of Illustrations                                     xxv

Heading to Chapter I.                                                  1

“He came down to see the place”                                        2

Mr. and Mrs. Bennet                                                    5

“I hope Mr. Bingley will like it”                                      6

“I’m the tallest”                                                      9

“He rode a black horse”                                               10

“When the party entered”                                              12

“She is tolerable”                                                    15

Heading to Chapter IV.                                                18

Heading to Chapter V.                                                 22

“Without once opening his lips”                                       24

Tailpiece to Chapter V.                                               26

Heading to Chapter VI.                                                27

“The entreaties of several”                                           31

“A note for Miss Bennet”                                              36

“Cheerful prognostics”                                                40

“The apothecary came”                                                 43

“Covering a screen”                                                   45

“Mrs. Bennet and her two youngest girls”                              53

Heading to Chapter X.                                                 60

“No, no; stay where you are”                                          67

“Piling up the fire”                                                  69

Heading to Chapter XII.                                               75

Heading to Chapter XIII.                                              78

Heading to Chapter XIV.                                               84

“Protested that he never read novels”                                 87

Heading to Chapter XV.                                                89

Heading to Chapter XVI.                                               95

“The officers of the ----shire”                                       97

“Delighted to see their dear friend again”                           108

Heading to Chapter XVIII.                                            113

“Such very superior dancing is not often seen”                       118

“To assure you in the most animated language”                        132
{{END}})FAF_CAL",
    R"FAF_CAL({{USR_O}}Read and briefly summarize the following public-domain literary excerpt.{{USR_C}}{{AST_O}}She felt as though she had been living in that part of the country for
ages and ages, for a hundred years, and it seemed to her that she knew
every stone, every tree on the road from the town to her school. Her
past was here, her present was here, and she could imagine no other
future than the school, the road to the town and back again, and again
the school and again the road....

She had got out of the habit of thinking of her past before she became
a schoolmistress, and had almost forgotten it. She had once had a father
and mother; they had lived in Moscow in a big flat near the Red Gate,
but of all that life there was left in her memory only something vague
and fluid like a dream. Her father had died when she was ten years old,
and her mother had died soon after.... She had a brother, an officer;
at first they used to write to each other, then her brother had given up
answering her letters, he had got out of the way of writing. Of her old
belongings, all that was left was a photograph of her mother, but it had
grown dim from the dampness of the school, and now nothing could be seen
but the hair and the eyebrows.

When they had driven a couple of miles, old Semyon, who was driving,
turned round and said:

“They have caught a government clerk in the town. They have taken him
away. The story is that with some Germans he killed Alexeyev, the Mayor,
in Moscow.”

“Who told you that?”

“They were reading it in the paper, in Ivan Ionov’s tavern.”

And again they were silent for a long time. Marya Vassilyevna thought of
her school, of the examination that was coming soon, and of the girl and
four boys she was sending up for it. And just as she was thinking about
the examination, she was overtaken by a neighboring landowner called
Hanov in a carriage with four horses, the very man who had been examiner
in her school the year before. When he came up to her he recognized her
and bowed.

“Good-morning,” he said to her. “You are driving home, I suppose.”

This Hanov, a man of forty with a listless expression and a face that
showed signs of wear, was beginning to look old, but was still handsome
and admired by women. He lived in his big homestead alone, and was not
in the service; and people used to say of him that he did nothing at
home but walk up and down the room whistling, or play chess with his
old footman. People said, too, that he drank heavily. And indeed at the
examination the year before the very papers he brought with him smelt of
wine and scent. He had been dressed all in new clothes on that occasion,{{END}})FAF_CAL",
    R"FAF_CAL({{USR_O}}Read and briefly summarize the following public-domain literary excerpt.{{USR_C}}{{AST_O}}“Vassilyevna, get ready,” Semyon called to her.

They set off. And again they went at a walking pace.

“A little while back they were building a school here in their Nizhneye
Gorodistche,” said Semyon, turning round. “It was a wicked thing that
was done!”

“Why, what?”

“They say the president put a thousand in his pocket, and the school
guardian another thousand in his, and the teacher five hundred.”

“The whole school only cost a thousand. It’s wrong to slander people,
grandfather. That’s all nonsense.”

“I don’t know,... I only tell you what folks say.”

But it was clear that Semyon did not believe the schoolmistress. The
peasants did not believe her. They always thought she received too large
a salary, twenty-one roubles a month (five would have been enough), and
that of the money that she collected from the children for the firewood
and the watchman the greater part she kept for herself. The guardian
thought the same as the peasants, and he himself made a profit off
the firewood and received payments from the peasants for being a
guardian--without the knowledge of the authorities.

The forest, thank God! was behind them, and now it would be flat, open
ground all the way to Vyazovye, and there was not far to go now. They
had to cross the river and then the railway line, and then Vyazovye was
in sight.

“Where are you driving?” Marya Vassilyevna asked Semyon. “Take the road
to the right to the bridge.”

“Why, we can go this way as well. It’s not deep enough to matter.”

“Mind you don’t drown the horse.”

“What?”

“Look, Hanov is driving to the bridge,” said Marya Vassilyevna, seeing
the four horses far away to the right. “It is he, I think.”

“It is. So he didn’t find Bakvist at home. What a pig-headed fellow he
is. Lord have mercy upon us! He’s driven over there, and what for? It’s
fully two miles nearer this way.”

They reached the river. In the summer it was a little stream easily
crossed by wading. It usually dried up in August, but now, after the
spring floods, it was a river forty feet in breadth, rapid, muddy, and
cold; on the bank and right up to the water there were fresh tracks of
wheels, so it had been crossed here.

“Go on!” shouted Semyon angrily and anxiously, tugging violently at the
reins and jerking his elbows as a bird does its wings. “Go on!”

The horse went on into the water up to his belly and stopped, but at
once went on again with an effort, and Marya Vassilyevna was aware of a
keen chilliness in her feet.
{{END}})FAF_CAL",
    R"FAF_CAL({{USR_O}}Read and briefly summarize the following public-domain literary excerpt.{{USR_C}}{{AST_O}}“Let us begin from the beginning,” said the artist.

The friends went into a narrow passage lighted by a lamp with a
reflector. When they opened the door a man in a black coat, with an
unshaven face like a flunkey’s, and sleepy-looking eyes, got up lazily
from a yellow sofa in the hall. The place smelt like a laundry with an
odor of vinegar in addition. A door from the hall led into a brightly
lighted room. The medical student and the artist stopped at this door
and, craning their necks, peeped into the room.

“Buona sera, signori, rigolleto--hugenotti--traviata!” began the artist,
with a theatrical bow.

“Havanna--tarakano--pistoleto!” said the medical student, pressing his
cap to his breast and bowing low.

Vassilyev was standing behind them. He would have liked to make a
theatrical bow and say something silly, too, but he only smiled, felt an
awkwardness that was like shame, and waited impatiently for what would
happen next.

A little fair girl of seventeen or eighteen, with short hair, in a short
light-blue frock with a bunch of white ribbon on her bosom, appeared in
the doorway.

“Why do you stand at the door?” she said. “Take off your coats and come
into the drawing-room.”

The medical student and the artist, still talking Italian, went into the
drawing-room. Vassilyev followed them irresolutely.

“Gentlemen, take off your coats!” the flunkey said sternly; “you can’t
go in like that.”

In the drawing-room there was, besides the girl, another woman, very
stout and tall, with a foreign face and bare arms. She was sitting near
the piano, laying out a game of patience on her lap. She took no notice
whatever of the visitors.

“Where are the other young ladies?” asked the medical student.

“They are having their tea,” said the fair girl. “Stepan,” she called,
“go and tell the young ladies some students have come!”

A little later a third young lady came into the room. She was wearing
a bright red dress with blue stripes. Her face was painted thickly
and unskillfully, her brow was hidden under her hair, and there was an
unblinking, frightened stare in her eyes. As she came in, she began
at once singing some song in a coarse, powerful contralto. After her a
fourth appeared, and after her a fifth....

In all this Vassilyev saw nothing new or interesting. It seemed to him
that that room, the piano, the looking-glass in its cheap gilt frame,
the bunch of white ribbon, the dress with the blue stripes, and the
blank indifferent faces, he had seen before and more than once. Of the{{END}})FAF_CAL",
    R"FAF_CAL({{USR_O}}Read and briefly summarize the following public-domain literary excerpt.{{USR_C}}{{AST_O}}DETEAILED CONTENTS. ON THE ORIGIN OF SPECIES.

INTRODUCTION.




CHAPTER I. VARIATION UNDER DOMESTICATION.

  Causes of Variability.
  Effects of Habit.
  Correlation of Growth.
  Inheritance.
  Character of Domestic Varieties.
  Difficulty of distinguishing between Varieties and Species.
  Origin of Domestic Varieties from one or more Species.
  Domestic Pigeons, their Differences and Origin.
  Principle of Selection anciently followed, its Effects.
  Methodical and Unconscious Selection.
  Unknown Origin of our Domestic Productions.
  Circumstances favourable to Man’s power of Selection.

CHAPTER 2. VARIATION UNDER NATURE.

  Variability.
  Individual Differences.
  Doubtful species.
  Wide ranging, much diffused, and common species vary most.
  Species of the larger genera in any country vary more than the
  species of the smaller genera.
  Many of the species of the larger genera resemble varieties in being
  very closely, but unequally, related to each other, and in having
  restricted ranges.

CHAPTER 3. STRUGGLE FOR EXISTENCE.

  Bears on natural selection.
  The term used in a wide sense.
  Geometrical powers of increase.
  Rapid increase of naturalised animals and plants.
  Nature of the checks to increase.
  Competition universal.
  Effects of climate.
  Protection from the number of individuals.
  Complex relations of all animals and plants throughout nature.
  Struggle for life most severe between individuals and varieties of
  the same species; often severe between species of the same genus.
  The relation of organism to organism the most important of all
  relations.

CHAPTER 4. NATURAL SELECTION.

  Natural Selection: its power compared with man’s selection, its power
  on characters of trifling importance, its power at all ages and on
  both sexes.
  Sexual Selection.
  On the generality of intercrosses between individuals of the same
  species.
  Circumstances favourable and unfavourable to Natural Selection,
  namely, intercrossing, isolation, number of individuals.
  Slow action.
  Extinction caused by Natural Selection.
  Divergence of Character, related to the diversity of inhabitants of
  any small area, and to naturalisation.
  Action of Natural Selection, through Divergence of Character and
  Extinction, on the descendants from a common parent.
  Explains the Grouping of all organic beings.

CHAPTER 5. LAWS OF VARIATION.

  Effects of external conditions.
  Use and disuse, combined with natural selection; organs of flight and
  of vision.
  Acclimatisation.
  Correlation of growth.
  Compensation and economy of growth.{{END}})FAF_CAL",
    R"FAF_CAL({{USR_O}}Read and briefly summarize the following public-domain literary excerpt.{{USR_C}}{{AST_O}}The author of the ‘Vestiges of Creation’ would, I presume, say that,
after a certain unknown number of
generations, some bird had given birth to a woodpecker, and some plant
to the misseltoe, and that these had been produced perfect as we now
see them; but this assumption seems to me to be no explanation, for it
leaves the case of the coadaptations of organic beings to each other
and to their physical conditions of life, untouched and unexplained.

It is, therefore, of the highest importance to gain a clear insight
into the means of modification and coadaptation. At the commencement of
my observations it seemed to me probable that a careful study of
domesticated animals and of cultivated plants would offer the best
chance of making out this obscure problem. Nor have I been
disappointed; in this and in all other perplexing cases I have
invariably found that our knowledge, imperfect though it be, of
variation under domestication, afforded the best and safest clue. I may
venture to express my conviction of the high value of such studies,
although they have been very commonly neglected by naturalists.

From these considerations, I shall devote the first chapter of this
Abstract to Variation under Domestication. We shall thus see that a
large amount of hereditary modification is at least possible, and, what
is equally or more important, we shall see how great is the power of
man in accumulating by his Selection successive slight variations. I
will then pass on to the variability of species in a state of nature;
but I shall, unfortunately, be compelled to treat this subject far too
briefly, as it can be treated properly only by giving long catalogues
of facts. We shall, however, be enabled to discuss what circumstances
are most favourable to variation. In the next chapter the Struggle for
Existence amongst all organic beings throughout the world, which
inevitably follows from their high geometrical powers of
increase, will be treated of. This is the doctrine of Malthus, applied
to the whole animal and vegetable kingdoms. As many more individuals of
each species are born than can possibly survive; and as, consequently,
there is a frequently recurring struggle for existence, it follows that
any being, if it vary however slightly in any manner profitable to
itself, under the complex and sometimes varying conditions of life,
will have a better chance of surviving, and thus be _naturally
selected_. From the strong principle of inheritance, any selected
variety will tend to propagate its new and modified form.
{{END}})FAF_CAL",
    R"FAF_CAL({{USR_O}}Read and briefly summarize the following public-domain literary excerpt.{{USR_C}}{{AST_O}}Habit also has a decided influence, as in the period of flowering with
plants when transported from one climate to another. In animals it has
a more marked effect; for instance, I find in the domestic duck that
the bones of the wing weigh less and the bones of the leg more, in
proportion to the whole skeleton, than do the same bones in the
wild-duck; and I presume that this change may be safely attributed to
the domestic duck flying much less, and walking more, than its wild
parent. The great and inherited development of the udders in cows and
goats in countries where they are habitually milked, in comparison with
the state of these organs in other countries, is another instance of
the effect of use. Not a single domestic animal can be named which has
not in some country drooping ears; and the view suggested by some
authors, that the drooping is due to the disuse of the muscles of the
ear, from the animals not being much alarmed by danger, seems probable.

There are many laws regulating variation, some few of which can be
dimly seen, and will be hereafter briefly mentioned. I will here only
allude to what may be called correlation of growth. Any change in the
embryo or larva will almost certainly entail changes in the mature
animal. In monstrosities, the correlations between quite distinct parts
are very curious; and many instances are given in Isidore Geoffroy St.
Hilaire’s great work on this subject. Breeders believe that long limbs
are almost always accompanied by an elongated head. Some instances of
correlation are quite whimsical; thus
cats with blue eyes are invariably deaf; colour and constitutional
peculiarities go together, of which many remarkable cases could be
given amongst animals and plants. From the facts collected by
Heusinger, it appears that white sheep and pigs are differently
affected from coloured individuals by certain vegetable poisons.
Hairless dogs have imperfect teeth; long-haired and coarse-haired
animals are apt to have, as is asserted, long or many horns; pigeons
with feathered feet have skin between their outer toes; pigeons with
short beaks have small feet, and those with long beaks large feet.
Hence, if man goes on selecting, and thus augmenting, any peculiarity,
he will almost certainly unconsciously modify other parts of the
structure, owing to the mysterious laws of the correlation of growth.

The result of the various, quite unknown, or dimly seen laws of
variation is infinitely complex and diversified. It is well worth while
carefully to study the several treatises published on some of our old{{END}})FAF_CAL",
    R"FAF_CAL({{USR_O}}Read and briefly summarize the following public-domain literary excerpt.{{USR_C}}{{AST_O}}Appendix

         Electrical Kite                                      327
         The Way to Wealth                                    331
         The Whistle                                          336
         A Letter to Samuel Mather                            34O

Bibliography                                                  343




ILLUSTRATIONS

Franklin at the Court of Louis XVI                 _Frontispiece_

  "He was therefore, feasted and invited to all the court
  parties. At these he sometimes met the old Duchess of
  Bourbon, who, being a chess player of about his force,
  they very generally played together. Happening once to
  put her king into prize, the Doctor took it. 'Ah,' says
  she, 'we do not take kings so.' 'We do in America,'
  said the Doctor."--Thomas Jefferson.


                                                             PAGE
Portrait of Franklin                                          vii

Pages 1 and 4 of _The Pennsylvania Gazette_, Number
  XL, the first number after Franklin took control            xxi

First page of _The New England Courant_ of December
  4-11, 1721                                                   33

"I was employed to carry the papers thro' the streets
  to the customers"                                            36

"She, standing at the door, saw me, and thought I
  made, as I certainly did, a most awkward, ridiculous
  appearance"                                                  48

"I took to working at press"                                   88

"I see him still at work when I go home from club"            120

Two pages from _Poor Richard's Almanac_ for 1736              171

"I regularly took my turn of duty there as a common
  soldier"                                                    204

"In the evening, hearing a great noise among them,
  the commissioners walk'd out to see what was the
  matter"                                                     224

"Our axes ... were immediately set to work to
  cut down trees"                                             278

"We now appeared very wide, and so far from each
  other in our opinions as to discourage all hope
  of agreement"                                               318

"You will find it stream out plentifully from the key
  on the approach of your knuckle"                            328

Father Abraham in his study                                   330

The end papers show, at the front, the Franklin arms and
  the Franklin seal; at the back, the medal given by the{{END}})FAF_CAL",
    R"FAF_CAL({{USR_O}}Read and briefly summarize the following public-domain literary excerpt.{{USR_C}}{{AST_O}}The notes one of my uncles (who had the same kind of curiosity in
collecting family anecdotes) once put into my hands, furnished me with
several particulars relating to our ancestors. From these notes I
learned that the family had lived in the same village, Ecton, in
Northamptonshire,[5] for three hundred years, and how much longer he
knew not (perhaps from the time when the name of Franklin, that before
was the name of an order of people,[6] was assumed by them as a
surname when others took surnames all over the kingdom), on a freehold
of about thirty acres, aided by the smith's business, which had
continued in the family till his time, the eldest son being always
bred to that business; a custom which he and my father followed as to
their eldest sons. When I searched the registers at Ecton, I found an
account of their births, marriages and burials from the year 1555
only, there being no registers kept in that parish at any time
preceding. By that register I perceived that I was the youngest son of
the youngest son for five generations back. My grandfather Thomas, who
was born in 1598, lived at Ecton till he grew too old to follow
business longer, when he went to live with his son John, a dyer at
Banbury, in Oxfordshire, with whom my father served an apprenticeship.
There my grandfather died and lies buried. We saw his gravestone in
1758. His eldest son Thomas lived in the house at Ecton, and left it
with the land to his only child, a daughter, who, with her husband,
one Fisher, of Wellingborough, sold it to Mr. Isted, now lord of the
manor there. My grandfather had four sons that grew up, viz.: Thomas,
John, Benjamin and Josiah. I will give you what account I can of them
at this distance from my papers, and if these are not lost in my
absence, you will among them find many more particulars.

    [5] See _Introduction_.

    [6] A small landowner.

Thomas was bred a smith under his father; but, being ingenious, and
encouraged in learning (as all my brothers were) by an Esquire Palmer,
then the principal gentleman in that parish, he qualified himself for
the business of scrivener; became a considerable man in the county;
was a chief mover of all public-spirited undertakings for the county
or town of Northampton, and his own village, of which many instances
were related of him; and much taken notice of and patronized by the
then Lord Halifax. He died in 1702, January 6, old style,[7] just four
years to a day before I was born. The account we received of his life
and character from some old people at Ecton, I remember, struck you as{{END}})FAF_CAL",
    R"FAF_CAL({{USR_O}}Read and briefly summarize the following public-domain literary excerpt.{{USR_C}}{{AST_O}}SCENE. Elsinore.




ACT I

SCENE I. Elsinore. A platform before the Castle.


Enter Francisco and Barnardo, two sentinels.

BARNARDO.
Who’s there?

FRANCISCO.
Nay, answer me. Stand and unfold yourself.

BARNARDO.
Long live the King!

FRANCISCO.
Barnardo?

BARNARDO.
He.

FRANCISCO.
You come most carefully upon your hour.

BARNARDO.
’Tis now struck twelve. Get thee to bed, Francisco.

FRANCISCO.
For this relief much thanks. ’Tis bitter cold,
And I am sick at heart.

BARNARDO.
Have you had quiet guard?

FRANCISCO.
Not a mouse stirring.

BARNARDO.
Well, good night.
If you do meet Horatio and Marcellus,
The rivals of my watch, bid them make haste.

Enter Horatio and Marcellus.

FRANCISCO.
I think I hear them. Stand, ho! Who is there?

HORATIO.
Friends to this ground.

MARCELLUS.
And liegemen to the Dane.

FRANCISCO.
Give you good night.

MARCELLUS.
O, farewell, honest soldier, who hath reliev’d you?

FRANCISCO.
Barnardo has my place. Give you good-night.

[_Exit._]

MARCELLUS.
Holla, Barnardo!

BARNARDO.
Say, what, is Horatio there?

HORATIO.
A piece of him.

BARNARDO.
Welcome, Horatio. Welcome, good Marcellus.

MARCELLUS.
What, has this thing appear’d again tonight?

BARNARDO.
I have seen nothing.

MARCELLUS.
Horatio says ’tis but our fantasy,
And will not let belief take hold of him
Touching this dreaded sight, twice seen of us.
Therefore I have entreated him along
With us to watch the minutes of this night,
That if again this apparition come
He may approve our eyes and speak to it.

HORATIO.
Tush, tush, ’twill not appear.

BARNARDO.
Sit down awhile,
And let us once again assail your ears,
That are so fortified against our story,
What we two nights have seen.

HORATIO.
Well, sit we down,
And let us hear Barnardo speak of this.

BARNARDO.
Last night of all,
When yond same star that’s westward from the pole,
Had made his course t’illume that part of heaven
Where now it burns, Marcellus and myself,
The bell then beating one—

MARCELLUS.
Peace, break thee off. Look where it comes again.

Enter Ghost.

BARNARDO.
In the same figure, like the King that’s dead.

MARCELLUS.
Thou art a scholar; speak to it, Horatio.

BARNARDO.
Looks it not like the King? Mark it, Horatio.

HORATIO.
Most like. It harrows me with fear and wonder.

BARNARDO
It would be spoke to.

MARCELLUS.
Question it, Horatio.

HORATIO.
What art thou that usurp’st this time of night,
Together with that fair and warlike form
In which the majesty of buried Denmark
Did sometimes march? By heaven I charge thee speak.

MARCELLUS.
It is offended.

BARNARDO.
See, it stalks away.
{{END}})FAF_CAL",
    R"FAF_CAL({{USR_O}}Read and briefly summarize the following public-domain literary excerpt.{{USR_C}}{{AST_O}}QUEEN.
Let not thy mother lose her prayers, Hamlet.
I pray thee stay with us; go not to Wittenberg.

HAMLET.
I shall in all my best obey you, madam.

KING.
Why, ’tis a loving and a fair reply.
Be as ourself in Denmark. Madam, come;
This gentle and unforc’d accord of Hamlet
Sits smiling to my heart; in grace whereof,
No jocund health that Denmark drinks today
But the great cannon to the clouds shall tell,
And the King’s rouse the heaven shall bruit again,
Re-speaking earthly thunder. Come away.

[_Exeunt all but Hamlet._]

HAMLET.
O that this too too solid flesh would melt,
Thaw, and resolve itself into a dew!
Or that the Everlasting had not fix’d
His canon ’gainst self-slaughter. O God! O God!
How weary, stale, flat, and unprofitable
Seem to me all the uses of this world!
Fie on’t! Oh fie! ’tis an unweeded garden
That grows to seed; things rank and gross in nature
Possess it merely. That it should come to this!
But two months dead—nay, not so much, not two:
So excellent a king; that was to this
Hyperion to a satyr; so loving to my mother,
That he might not beteem the winds of heaven
Visit her face too roughly. Heaven and earth!
Must I remember? Why, she would hang on him
As if increase of appetite had grown
By what it fed on; and yet, within a month—
Let me not think on’t—Frailty, thy name is woman!
A little month, or ere those shoes were old
With which she followed my poor father’s body
Like Niobe, all tears.—Why she, even she—
O God! A beast that wants discourse of reason
Would have mourn’d longer,—married with mine uncle,
My father’s brother; but no more like my father
Than I to Hercules. Within a month,
Ere yet the salt of most unrighteous tears
Had left the flushing in her galled eyes,
She married. O most wicked speed, to post
With such dexterity to incestuous sheets!
It is not, nor it cannot come to good.
But break, my heart, for I must hold my tongue.

Enter Horatio, Marcellus and Barnardo.

HORATIO.
Hail to your lordship!

HAMLET.
I am glad to see you well:
Horatio, or I do forget myself.

HORATIO.
The same, my lord,
And your poor servant ever.

HAMLET.
Sir, my good friend;
I’ll change that name with you:
And what make you from Wittenberg, Horatio?—
Marcellus?

MARCELLUS.
My good lord.

HAMLET.
I am very glad to see you.—Good even, sir.—
But what, in faith, make you from Wittenberg?

HORATIO.
A truant disposition, good my lord.

HAMLET.
I would not hear your enemy say so;
Nor shall you do my ear that violence,
To make it truster of your own report
Against yourself. I know you are no truant.{{END}})FAF_CAL",
    R"FAF_CAL({{USR_O}}Read and briefly summarize the following public-domain literary excerpt.{{USR_C}}{{AST_O}}OPHELIA.
I shall obey, my lord.

[_Exeunt._]

 SCENE IV. The platform.

Enter Hamlet, Horatio and Marcellus.

HAMLET.
The air bites shrewdly; it is very cold.

HORATIO.
It is a nipping and an eager air.

HAMLET.
What hour now?

HORATIO.
I think it lacks of twelve.

MARCELLUS.
No, it is struck.

HORATIO.
Indeed? I heard it not. It then draws near the season
Wherein the spirit held his wont to walk.

[_A flourish of trumpets, and ordnance shot off within._]

What does this mean, my lord?

HAMLET.
The King doth wake tonight and takes his rouse,
Keeps wassail, and the swaggering upspring reels;
And as he drains his draughts of Rhenish down,
The kettle-drum and trumpet thus bray out
The triumph of his pledge.

HORATIO.
Is it a custom?

HAMLET.
Ay marry is’t;
And to my mind, though I am native here,
And to the manner born, it is a custom
More honour’d in the breach than the observance.
This heavy-headed revel east and west
Makes us traduc’d and tax’d of other nations:
They clepe us drunkards, and with swinish phrase
Soil our addition; and indeed it takes
From our achievements, though perform’d at height,
The pith and marrow of our attribute.
So oft it chances in particular men
That for some vicious mole of nature in them,
As in their birth, wherein they are not guilty,
Since nature cannot choose his origin,
By their o’ergrowth of some complexion,
Oft breaking down the pales and forts of reason;
Or by some habit, that too much o’erleavens
The form of plausive manners;—that these men,
Carrying, I say, the stamp of one defect,
Being Nature’s livery or Fortune’s star,—
His virtues else,—be they as pure as grace,
As infinite as man may undergo,
Shall in the general censure take corruption
From that particular fault. The dram of evil
Doth all the noble substance of a doubt
To his own scandal.

HORATIO.
Look, my lord, it comes!

Enter Ghost.

HAMLET.
Angels and ministers of grace defend us!
Be thou a spirit of health or goblin damn’d,
Bring with thee airs from heaven or blasts from hell,
Be thy intents wicked or charitable,
Thou com’st in such a questionable shape
That I will speak to thee. I’ll call thee Hamlet,
King, father, royal Dane. O, answer me!
Let me not burst in ignorance; but tell
Why thy canoniz’d bones, hearsed in death,
Have burst their cerements; why the sepulchre,
Wherein we saw thee quietly inurn’d,
Hath op’d his ponderous and marble jaws
To cast thee up again! What may this mean,
That thou, dead corse, again in complete steel,
Revisit’st thus the glimpses of the moon,{{END}})FAF_CAL",
    R"FAF_CAL({{USR_O}}Read and briefly summarize the following public-domain literary excerpt.{{USR_C}}{{AST_O}}There are several small chapels in this edifice, in which are the
monuments of many illustrious persons; particularly of Edward, Earl
of Lincoln, a renowned naval warrior; George Manners, Lord Roos, and
Anne, his consort, niece of Edward the Fourth; Anne, Duchess of Exeter,
mother of that lady, and sister to the king; Sir Reginald Bray, before
mentioned; and Charles Brandon, Duke of Suffolk, who married the sister
of King Henry the Eighth.

At the east end of St. George's Chapel is a freestone edifice, built by
Henry the Seventh, as a burial-place for himself and his successors; but
afterwards altering his purpose, he began the more noble structure at
Westminster; and this remained neglected until Cardinal Wolsey obtained
a grant of it from Henry the Eighth, and, with a profusion of expense,
began here a sumptuous monument for himself, whence this building
obtained the name of Wolsey's _Tomb House_. This monument was so
magnificently built, that it exceeded that of Henry the Seventh, in
Westminster Abbey; and at the time of the cardinal's disgrace, the tomb
was so far executed, that Benedetto, a statuary of Florence, received
4,250 ducats for what he had already done; and 380l. 18s. had been paid
for gilding only half of this monument. The cardinal dying soon after
his disgrace, was buried in the cathedral at York, and the monument
remained unfinished. In 1646, the statues and figures of gilt copper,
of exquisite workmanship, were sold. James the Second converted this
building into a Popish chapel, and mass was publicly performed here.
The ceiling was painted by Verrio, and the walls were finely ornamented
and painted; but the whole having been neglected since the reign of
James the Second, it fell into a complete state of decay, from which,
however, it was some years ago retrieved by George the Third, who had it
magnificently completed (under the direction of the late James Wyatt,
Esq.) in accordance with the original style, and a _mausoleum_
constructed within, as a burial-place for the royal family.

Windsor Castle, as the reader may recollect, was magnificently re-built
by William of Wykeham, who was Clerk of the Works to Edward the Third,
in 1356. Little now remains of Wykeham's workmanship, save the round
tower, and this has just been raised considerably. Wykeham had power
to press all sorts of artificers, and to provide stone, timber, and all
necessary materials for conveyance and erection. Indeed, Edward caused
workmen to be impressed out of London and several counties, to the
number of five or six hundred, by writs directed to the various{{END}})FAF_CAL",
    R"FAF_CAL({{USR_O}}Read and briefly summarize the following public-domain literary excerpt.{{USR_C}}{{AST_O}}"If a sailor who knows he is dying, has a captain who pleases him,
he is very likely to send a message by the surgeon to beg a visit--not
often to trouble his commander with any commission, but merely to say
something at parting. No officer, of course, would ever refuse to grant
such an interview, but it appears to me it should always be volunteered;
for many men may wish it, whose habitual respect would disincline them
to take such a liberty, even at the moment when all distinctions are
about to cease.

"Very shortly after poor Jack dies, he is prepared for his deep-sea
grave by his messmates, who, with the assistance of the sailmaker, and
in the presence of the master-at-arms, sew him up in his hammock, and,
having placed a couple of cannon-shot at his feet, they rest the body
(which now not a little resembles an Egyptian mummy) on a spare grating.
Some portion of the bedding and clothes are always made up in the
package--apparently to prevent the form being too much seen. It is then
carried aft, and, being placed across the after-hatchway, the union
jack is thrown over all. Sometimes it is placed between two of the guns,
under the half deck; bat generally, I think, he is laid where I have
mentioned, just abaft the mainmast. I should have mentioned before, that
as soon as the surgeon's ineffectual professional offices are at an end,
he walks to the quarter-deck, and reports to the officer of the watch
that one of his patients has just expired. At whatever hour of the day
or night this occurs, the captain is immediately made acquainted with
the circumstance.

"Next day, generally about eleven o'clock, the bell on which the
half-hours are struck, is tolled for the funeral, and all who choose
to be present, assemble on the gangways, booms, and round the mainmast,
while the forepart of the quarter-deck is occupied by the officers. In
some ships--and it ought perhaps to be so in all--it is made imperative
on the officers and crew to attend the ceremony. If such attendance be
a proper mark of respect to a professional brother--as it surely is--it
ought to be enforced, and not left to caprice. There may, indeed, be
times of great fatigue, when it would harass men and officers,
needlessly, to oblige them to come on deck for every funeral, and upon
such occasions the watch on deck may be sufficient. Or, when some dire
disease gets into a ship, and is cutting down her crew by its daily and
nightly, or it maybe hourly ravages, and when, two or three times in a
watch, the ceremony must be repeated, those only, whose turn it is to be{{END}})FAF_CAL",
    R"FAF_CAL({{USR_O}}Read and briefly summarize the following public-domain literary excerpt.{{USR_C}}{{AST_O}}several times on riding to low water mark (about
three quarters of a mile out) been nearly involved in a quick-sand
adventure. Landward, the ground is broken and elevated, and thickly
studded with gentlemen's seats the whole distance; many of which are
embosomed in wood, and have a beautiful effect. Marino, an extensive
new mansion in the Elizabethan or old English style of architecture,
belonging to Mr. J.H. Vivian, and Woodlands Castle, the seat of General
Warde, which is very picturesque, are particularly deserving of
attention. After passing the hamlet of Norton, you near Oystermouth
Castle, an extensive and splendid Gothic ruin, in fine preservation,
which rears its "ivy-mantled" walls, above an eminence adjoining the
road. Some suppose it to have been built by Henry de Newburgh, Earl
of Warwick, in Henry the First's reign; others ascribe it on better
authority to the Lords Braose, of Gower, in the reign of John; it is now
the property of the Duke of Beaufort, whose care in its preservation
cannot be too much commended. The inspection of this interesting ruin
will repay the traveller:


  By the grim storm-clouds overcast,
  Even like a spectre of the past,--
  Of rapine, feudal strife, and blood,
    Thou tellest an old, wild, warlike story,
  When squadrons on thy ramparts stood,
    With spear and shield in martial glory!

  DELTA.


The walls are very lofty and not much injured by time; the plan of the
various chambers, extensive vaults and chambers in the inner courtyard,
can be perfectly distinguished. The general form of the castle, which
must once have been very strong, is nearly a square, with a projecting
gatehouse to the S.E. which is almost perfect. The keep on the eastern
side commands a lovely view. About half a mile further is the village of
Oystermouth, clustering with its whitewashed roofs along the foot and
declivity of a high mass of rock, which juts boldly out into the sea
for half a mile, forming the south-eastern extremity of Gower, and
terminating Swansea Bay. The village is celebrated as a bathing place,
and for its extensive fishery for oysters, with which it supplies
Bristol, Gloucestershire, North Somerset, &c. This trade gives
occupation to a considerable number of fishermen who are the chief
inhabitants of the place; but in the spring and summer, Oystermouth,
in consequence of the great beauty of the situation, and its extreme
salubrity, is completely filled with strangers, and high rates are
obtained for lodgings; the accommodations are mostly indifferent, though{{END}})FAF_CAL",
    R"FAF_CAL({{USR_O}}Read and briefly summarize the following public-domain literary excerpt.{{USR_C}}{{AST_O}}I had seen little of Holmes lately. My marriage had drifted us away
from each other. My own complete happiness, and the home-centred
interests which rise up around the man who first finds himself master
of his own establishment, were sufficient to absorb all my attention,
while Holmes, who loathed every form of society with his whole Bohemian
soul, remained in our lodgings in Baker Street, buried among his old
books, and alternating from week to week between cocaine and ambition,
the drowsiness of the drug, and the fierce energy of his own keen
nature. He was still, as ever, deeply attracted by the study of crime,
and occupied his immense faculties and extraordinary powers of
observation in following out those clues, and clearing up those
mysteries which had been abandoned as hopeless by the official police.
From time to time I heard some vague account of his doings: of his
summons to Odessa in the case of the Trepoff murder, of his clearing up
of the singular tragedy of the Atkinson brothers at Trincomalee, and
finally of the mission which he had accomplished so delicately and
successfully for the reigning family of Holland. Beyond these signs of
his activity, however, which I merely shared with all the readers of
the daily press, I knew little of my former friend and companion.

One night—it was on the twentieth of March, 1888—I was returning from a
journey to a patient (for I had now returned to civil practice), when
my way led me through Baker Street. As I passed the well-remembered
door, which must always be associated in my mind with my wooing, and
with the dark incidents of the Study in Scarlet, I was seized with a
keen desire to see Holmes again, and to know how he was employing his
extraordinary powers. His rooms were brilliantly lit, and, even as I
looked up, I saw his tall, spare figure pass twice in a dark silhouette
against the blind. He was pacing the room swiftly, eagerly, with his
head sunk upon his chest and his hands clasped behind him. To me, who
knew his every mood and habit, his attitude and manner told their own
story. He was at work again. He had risen out of his drug-created
dreams and was hot upon the scent of some new problem. I rang the bell
and was shown up to the chamber which had formerly been in part my own.

His manner was not effusive. It seldom was; but he was glad, I think,
to see me. With hardly a word spoken, but with a kindly eye, he waved
me to an armchair, threw across his case of cigars, and indicated a
spirit case and a gasogene in the corner. Then he stood before the fire{{END}})FAF_CAL",
    R"FAF_CAL({{USR_O}}Read and briefly summarize the following public-domain literary excerpt.{{USR_C}}{{AST_O}}“If your Majesty would condescend to state your case,” he remarked, “I
should be better able to advise you.”

The man sprang from his chair and paced up and down the room in
uncontrollable agitation. Then, with a gesture of desperation, he tore
the mask from his face and hurled it upon the ground. “You are right,”
he cried; “I am the King. Why should I attempt to conceal it?”

“Why, indeed?” murmured Holmes. “Your Majesty had not spoken before I
was aware that I was addressing Wilhelm Gottsreich Sigismond von
Ormstein, Grand Duke of Cassel-Felstein, and hereditary King of
Bohemia.”

“But you can understand,” said our strange visitor, sitting down once
more and passing his hand over his high white forehead, “you can
understand that I am not accustomed to doing such business in my own
person. Yet the matter was so delicate that I could not confide it to
an agent without putting myself in his power. I have come _incognito_
from Prague for the purpose of consulting you.”

“Then, pray consult,” said Holmes, shutting his eyes once more.

“The facts are briefly these: Some five years ago, during a lengthy
visit to Warsaw, I made the acquaintance of the well-known adventuress,
Irene Adler. The name is no doubt familiar to you.”

“Kindly look her up in my index, Doctor,” murmured Holmes without
opening his eyes. For many years he had adopted a system of docketing
all paragraphs concerning men and things, so that it was difficult to
name a subject or a person on which he could not at once furnish
information. In this case I found her biography sandwiched in between
that of a Hebrew rabbi and that of a staff-commander who had written a
monograph upon the deep-sea fishes.

“Let me see!” said Holmes. “Hum! Born in New Jersey in the year 1858.
Contralto—hum! La Scala, hum! Prima donna Imperial Opera of Warsaw—yes!
Retired from operatic stage—ha! Living in London—quite so! Your
Majesty, as I understand, became entangled with this young person,
wrote her some compromising letters, and is now desirous of getting
those letters back.”

“Precisely so. But how—”

“Was there a secret marriage?”

“None.”

“No legal papers or certificates?”

“None.”

“Then I fail to follow your Majesty. If this young person should
produce her letters for blackmailing or other purposes, how is she to
prove their authenticity?”

“There is the writing.”

“Pooh, pooh! Forgery.”

“My private note-paper.”

“Stolen.”

“My own seal.”

“Imitated.”

“My photograph.”

“Bought.”
{{END}})FAF_CAL",
    R"FAF_CAL({{USR_O}}Read and briefly summarize the following public-domain literary excerpt.{{USR_C}}{{AST_O}}“‘Thank God,’ he cried. ‘You’ll do. Come! Come!’

“‘What then?’ I asked.

“‘Come, man, come, only three minutes, or it won’t be legal.’

“I was half-dragged up to the altar, and before I knew where I was I
found myself mumbling responses which were whispered in my ear, and
vouching for things of which I knew nothing, and generally assisting in
the secure tying up of Irene Adler, spinster, to Godfrey Norton,
bachelor. It was all done in an instant, and there was the gentleman
thanking me on the one side and the lady on the other, while the
clergyman beamed on me in front. It was the most preposterous position
in which I ever found myself in my life, and it was the thought of it
that started me laughing just now. It seems that there had been some
informality about their license, that the clergyman absolutely refused
to marry them without a witness of some sort, and that my lucky
appearance saved the bridegroom from having to sally out into the
streets in search of a best man. The bride gave me a sovereign, and I
mean to wear it on my watch chain in memory of the occasion.”

“This is a very unexpected turn of affairs,” said I; “and what then?”

“Well, I found my plans very seriously menaced. It looked as if the
pair might take an immediate departure, and so necessitate very prompt
and energetic measures on my part. At the church door, however, they
separated, he driving back to the Temple, and she to her own house. ‘I
shall drive out in the park at five as usual,’ she said as she left
him. I heard no more. They drove away in different directions, and I
went off to make my own arrangements.”

“Which are?”

“Some cold beef and a glass of beer,” he answered, ringing the bell. “I
have been too busy to think of food, and I am likely to be busier still
this evening. By the way, Doctor, I shall want your co-operation.”

“I shall be delighted.”

“You don’t mind breaking the law?”

“Not in the least.”

“Nor running a chance of arrest?”

“Not in a good cause.”

“Oh, the cause is excellent!”

“Then I am your man.”

“I was sure that I might rely on you.”

“But what is it you wish?”

“When Mrs. Turner has brought in the tray I will make it clear to you.
Now,” he said as he turned hungrily on the simple fare that our
landlady had provided, “I must discuss it while I eat, for I have not
much time. It is nearly five now. In two hours we must be on the scene
of action. Miss Irene, or Madame, rather, returns from her drive at{{END}})FAF_CAL",
    R"FAF_CAL({{USR_O}}Read and briefly summarize the following public-domain literary excerpt.{{USR_C}}{{AST_O}}CHAPTER 53. The Gam.

CHAPTER 54. The Town-Ho’s Story.

CHAPTER 55. Of the Monstrous Pictures of Whales.

CHAPTER 56. Of the Less Erroneous Pictures of Whales, and the True
Pictures of Whaling Scenes.

CHAPTER 57. Of Whales in Paint; in Teeth; in Wood; in Sheet-Iron; in
Stone; in Mountains; in Stars.

CHAPTER 58. Brit.

CHAPTER 59. Squid.

CHAPTER 60. The Line.

CHAPTER 61. Stubb Kills a Whale.

CHAPTER 62. The Dart.

CHAPTER 63. The Crotch.

CHAPTER 64. Stubb’s Supper.

CHAPTER 65. The Whale as a Dish.

CHAPTER 66. The Shark Massacre.

CHAPTER 67. Cutting In.

CHAPTER 68. The Blanket.

CHAPTER 69. The Funeral.

CHAPTER 70. The Sphynx.

CHAPTER 71. The Jeroboam’s Story.

CHAPTER 72. The Monkey-Rope.

CHAPTER 73. Stubb and Flask kill a Right Whale; and Then Have a Talk
over Him.

CHAPTER 74. The Sperm Whale’s Head—Contrasted View.

CHAPTER 75. The Right Whale’s Head—Contrasted View.

CHAPTER 76. The Battering-Ram.

CHAPTER 77. The Great Heidelburgh Tun.

CHAPTER 78. Cistern and Buckets.

CHAPTER 79. The Prairie.

CHAPTER 80. The Nut.

CHAPTER 81. The Pequod Meets The Virgin.

CHAPTER 82. The Honor and Glory of Whaling.

CHAPTER 83. Jonah Historically Regarded.

CHAPTER 84. Pitchpoling.

CHAPTER 85. The Fountain.

CHAPTER 86. The Tail.

CHAPTER 87. The Grand Armada.

CHAPTER 88. Schools and Schoolmasters.

CHAPTER 89. Fast-Fish and Loose-Fish.

CHAPTER 90. Heads or Tails.

CHAPTER 91. The Pequod Meets The Rose-Bud.

CHAPTER 92. Ambergris.

CHAPTER 93. The Castaway.

CHAPTER 94. A Squeeze of the Hand.

CHAPTER 95. The Cassock.

CHAPTER 96. The Try-Works.

CHAPTER 97. The Lamp.

CHAPTER 98. Stowing Down and Clearing Up.

CHAPTER 99. The Doubloon.

CHAPTER 100. Leg and Arm.

CHAPTER 101. The Decanter.

CHAPTER 102. A Bower in the Arsacides.

CHAPTER 103. Measurement of The Whale’s Skeleton.

CHAPTER 104. The Fossil Whale.

CHAPTER 105. Does the Whale’s Magnitude Diminish?—Will He Perish?

CHAPTER 106. Ahab’s Leg.

CHAPTER 107. The Carpenter.

CHAPTER 108. Ahab and the Carpenter.

CHAPTER 109. Ahab and Starbuck in the Cabin.

CHAPTER 110. Queequeg in His Coffin.

CHAPTER 111. The Pacific.

CHAPTER 112. The Blacksmith.

CHAPTER 113. The Forge.

CHAPTER 114. The Gilder.

CHAPTER 115. The Pequod Meets The Bachelor.

CHAPTER 116. The Dying Whale.

CHAPTER 117. The Whale Watch.

CHAPTER 118. The Quadrant.

CHAPTER 119. The Candles.

CHAPTER 120. The Deck Towards the End of the First Night Watch.

CHAPTER 121. Midnight.—The Forecastle Bulwarks.

CHAPTER 122. Midnight Aloft.—Thunder and Lightning.

CHAPTER 123. The Musket.
{{END}})FAF_CAL",
    R"FAF_CAL({{USR_O}}Read and briefly summarize the following public-domain literary excerpt.{{USR_C}}{{AST_O}}“Myself have agreed to try whether I can master and kill this
  Sperma-ceti whale, for I could never hear of any of that sort that
  was killed by any man, such is his fierceness and swiftness.”
  —_Richard Strafford’s Letter from the Bermudas. Phil. Trans. A.D._
  1668.

  “Whales in the sea God’s voice obey.” —_N. E. Primer_.

  “We saw also abundance of large whales, there being more in those
  southern seas, as I may say, by a hundred to one; than we have to the
  northward of us.” —_Captain Cowley’s Voyage round the Globe, A.D._
  1729.

  “... and the breath of the whale is frequently attended with such an
  insupportable smell, as to bring on a disorder of the brain.”
  —_Ulloa’s South America_.


  “To fifty chosen sylphs of special note, We trust the important
  charge, the petticoat. Oft have we known that seven-fold fence to
  fail, Tho’ stuffed with hoops and armed with ribs of whale.” —_Rape
  of the Lock_.



  “If we compare land animals in respect to magnitude, with those that
  take up their abode in the deep, we shall find they will appear
  contemptible in the comparison. The whale is doubtless the largest
  animal in creation.” —_Goldsmith, Nat. Hist_.

  “If you should write a fable for little fishes, you would make them
  speak like great whales.” —_Goldsmith to Johnson_.

  “In the afternoon we saw what was supposed to be a rock, but it was
  found to be a dead whale, which some Asiatics had killed, and were
  then towing ashore. They seemed to endeavor to conceal themselves
  behind the whale, in order to avoid being seen by us.” —_Cook’s
  Voyages_.

  “The larger whales, they seldom venture to attack. They stand in so
  great dread of some of them, that when out at sea they are afraid to
  mention even their names, and carry dung, lime-stone, juniper-wood,
  and some other articles of the same nature in their boats, in order
  to terrify and prevent their too near approach.” —_Uno Von Troil’s
  Letters on Banks’s and Solander’s Voyage to Iceland in_ 1772.

  “The Spermacetti Whale found by the Nantuckois, is an active, fierce
  animal, and requires vast address and boldness in the fishermen.”
  —_Thomas Jefferson’s Whale Memorial to the French minister in_ 1778.

  “And pray, sir, what in the world is equal to it?” —_Edmund Burke’s
  reference in Parliament to the Nantucket Whale-Fishery_.

  “Spain—a great whale stranded on the shores of Europe.” —_Edmund
  Burke_. (_somewhere_.)
{{END}})FAF_CAL",
    R"FAF_CAL({{USR_O}}Read and briefly summarize the following public-domain literary excerpt.{{USR_C}}{{AST_O}}CHAPTER 1. Loomings.

Call me Ishmael. Some years ago—never mind how long precisely—having
little or no money in my purse, and nothing particular to interest me
on shore, I thought I would sail about a little and see the watery part
of the world. It is a way I have of driving off the spleen and
regulating the circulation. Whenever I find myself growing grim about
the mouth; whenever it is a damp, drizzly November in my soul; whenever
I find myself involuntarily pausing before coffin warehouses, and
bringing up the rear of every funeral I meet; and especially whenever
my hypos get such an upper hand of me, that it requires a strong moral
principle to prevent me from deliberately stepping into the street, and
methodically knocking people’s hats off—then, I account it high time to
get to sea as soon as I can. This is my substitute for pistol and ball.
With a philosophical flourish Cato throws himself upon his sword; I
quietly take to the ship. There is nothing surprising in this. If they
but knew it, almost all men in their degree, some time or other,
cherish very nearly the same feelings towards the ocean with me.

There now is your insular city of the Manhattoes, belted round by
wharves as Indian isles by coral reefs—commerce surrounds it with her
surf. Right and left, the streets take you waterward. Its extreme
downtown is the battery, where that noble mole is washed by waves, and
cooled by breezes, which a few hours previous were out of sight of
land. Look at the crowds of water-gazers there.

Circumambulate the city of a dreamy Sabbath afternoon. Go from Corlears
Hook to Coenties Slip, and from thence, by Whitehall, northward. What
do you see?—Posted like silent sentinels all around the town, stand
thousands upon thousands of mortal men fixed in ocean reveries. Some
leaning against the spiles; some seated upon the pier-heads; some
looking over the bulwarks of ships from China; some high aloft in the
rigging, as if striving to get a still better seaward peep. But these
are all landsmen; of week days pent up in lath and plaster—tied to
counters, nailed to benches, clinched to desks. How then is this? Are
the green fields gone? What do they here?

But look! here come more crowds, pacing straight for the water, and
seemingly bound for a dive. Strange! Nothing will content them but the
extremest limit of the land; loitering under the shady lee of yonder
warehouses will not suffice. No. They must get just as nigh the water
as they possibly can without falling in. And there they stand—miles of{{END}})FAF_CAL",
    R"FAF_CAL({{USR_O}}Read and briefly summarize the following public-domain literary excerpt.{{USR_C}}{{AST_O}}BOOK IV. OF SYSTEMS OF POLITICAL ECONOMY.
 CHAPTER I. OF THE PRINCIPLE OF THE COMMERCIAL OR
MERCANTILE SYSTEM.
 CHAPTER II. OF RESTRAINTS UPON IMPORTATION FROM FOREIGN
COUNTRIES OF SUCH GOODS AS CAN BE PRODUCED AT HOME.
 CHAPTER III. OF THE EXTRAORDINARY RESTRAINTS UPON THE
IMPORTATION OF GOODS OF ALMOST ALL KINDS, FROM THOSE COUNTRIES WITH WHICH THE
BALANCE IS SUPPOSED TO BE DISADVANTAGEOUS.
 CHAPTER IV. OF DRAWBACKS.
 CHAPTER V. OF BOUNTIES.
 CHAPTER VI. OF TREATIES OF COMMERCE.
 CHAPTER VII. OF COLONIES.
 CHAPTER VIII. CONCLUSION OF THE MERCANTILE SYSTEM.
 CHAPTER IX. OF THE AGRICULTURAL SYSTEMS, OR OF THOSE
SYSTEMS OF POLITICAL ECONOMY WHICH REPRESENT THE PRODUCE OF LAND, AS EITHER
THE SOLE OR THE PRINCIPAL SOURCE OF THE REVENUE AND WEALTH OF EVERY COUNTRY.

 BOOK V. OF THE REVENUE OF THE SOVEREIGN OR COMMONWEALTH
 CHAPTER I. OF THE EXPENSES OF THE SOVEREIGN OR COMMONWEALTH.
 CHAPTER II. OF THE SOURCES OF THE GENERAL OR PUBLIC
REVENUE OF THE SOCIETY.
 CHAPTER III. OF PUBLIC DEBTS.



INTRODUCTION AND PLAN OF THE WORK.



      The annual labour of every nation is the fund which originally supplies it
      with all the necessaries and conveniencies of life which it annually
      consumes, and which consist always either in the immediate produce of that
      labour, or in what is purchased with that produce from other nations.

      According, therefore, as this produce, or what is purchased with it, bears
      a greater or smaller proportion to the number of those who are to consume
      it, the nation will be better or worse supplied with all the necessaries
      and conveniencies for which it has occasion.

      But this proportion must in every nation be regulated by two different
      circumstances: first, by the skill, dexterity, and judgment with which its
      labour is generally applied; and, secondly, by the proportion between the
      number of those who are employed in useful labour, and that of those who
      are not so employed. Whatever be the soil, climate, or extent of territory
      of any particular nation, the abundance or scantiness of its annual supply
      must, in that particular situation, depend upon those two circumstances.

      The abundance or scantiness of this supply, too, seems to depend more upon
      the former of those two circumstances than upon the latter. Among the
      savage nations of hunters and fishers, every individual who is able to
      work is more or less employed in useful labour, and endeavours to provide,{{END}})FAF_CAL",
    R"FAF_CAL({{USR_O}}Read and briefly summarize the following public-domain literary excerpt.{{USR_C}}{{AST_O}}In every other art and manufacture, the effects of the division of labour
      are similar to what they are in this very trifling one, though, in many of
      them, the labour can neither be so much subdivided, nor reduced to so
      great a simplicity of operation. The division of labour, however, so far
      as it can be introduced, occasions, in every art, a proportionable
      increase of the productive powers of labour. The separation of different
      trades and employments from one another, seems to have taken place in
      consequence of this advantage. This separation, too, is generally carried
      furthest in those countries which enjoy the highest degree of industry and
      improvement; what is the work of one man, in a rude state of society,
      being generally that of several in an improved one. In every improved
      society, the farmer is generally nothing but a farmer; the manufacturer,
      nothing but a manufacturer. The labour, too, which is necessary to produce
      any one complete manufacture, is almost always divided among a great
      number of hands. How many different trades are employed in each branch of
      the linen and woollen manufactures, from the growers of the flax and the
      wool, to the bleachers and smoothers of the linen, or to the dyers and
      dressers of the cloth! The nature of agriculture, indeed, does not admit
      of so many subdivisions of labour, nor of so complete a separation of one
      business from another, as manufactures. It is impossible to separate so
      entirely the business of the grazier from that of the corn-farmer, as the
      trade of the carpenter is commonly separated from that of the smith. The
      spinner is almost always a distinct person from the weaver; but the
      ploughman, the harrower, the sower of the seed, and the reaper of the
      corn, are often the same. The occasions for those different sorts of
      labour returning with the different seasons of the year, it is impossible
      that one man should be constantly employed in any one of them. This
      impossibility of making so complete and entire a separation of all the
      different branches of labour employed in agriculture, is perhaps the
      reason why the improvement of the productive powers of labour, in this
      art, does not always keep pace with their improvement in manufactures. The
      most opulent nations, indeed, generally excel all their neighbours in
      agriculture as well as in manufactures; but they are commonly more{{END}})FAF_CAL",
    R"FAF_CAL({{USR_O}}Read and briefly summarize the following public-domain literary excerpt.{{USR_C}}{{AST_O}}Observe the accommodation of the most common artificer or daylabourer in a
      civilized and thriving country, and you will perceive that the number of
      people, of whose industry a part, though but a small part, has been
      employed in procuring him this accommodation, exceeds all computation. The
      woollen coat, for example, which covers the day-labourer, as coarse and
      rough as it may appear, is the produce of the joint labour of a great
      multitude of workmen. The shepherd, the sorter of the wool, the
      wool-comber or carder, the dyer, the scribbler, the spinner, the weaver,
      the fuller, the dresser, with many others, must all join their different
      arts in order to complete even this homely production. How many merchants
      and carriers, besides, must have been employed in transporting the
      materials from some of those workmen to others who often live in a very
      distant part of the country? How much commerce and navigation in
      particular, how many ship-builders, sailors, sail-makers, rope-makers,
      must have been employed in order to bring together the different drugs
      made use of by the dyer, which often come from the remotest corners of the
      world? What a variety of labour, too, is necessary in order to produce the
      tools of the meanest of those workmen! To say nothing of such complicated
      machines as the ship of the sailor, the mill of the fuller, or even the
      loom of the weaver, let us consider only what a variety of labour is
      requisite in order to form that very simple machine, the shears with which
      the shepherd clips the wool. The miner, the builder of the furnace for
      smelting the ore, the feller of the timber, the burner of the charcoal to
      be made use of in the smelting-house, the brickmaker, the bricklayer, the
      workmen who attend the furnace, the millwright, the forger, the smith,
      must all of them join their different arts in order to produce them. Were
      we to examine, in the same manner, all the different parts of his dress
      and household furniture, the coarse linen shirt which he wears next his
      skin, the shoes which cover his feet, the bed which he lies on, and all
      the different parts which compose it, the kitchen-grate at which he
      prepares his victuals, the coals which he makes use of for that purpose,
      dug from the bowels of the earth, and brought to him, perhaps, by a long
      sea and a long land-carriage, all the other utensils of his kitchen, all{{END}})FAF_CAL",
    R"FAF_CAL({{USR_O}}Read and briefly summarize the following public-domain literary excerpt.{{USR_C}}{{AST_O}}CHAPTER VII.
A Tempest at Night--Spain and Africa on Exhibition--Greeting a Majestic
Stranger--The Pillars of Hercules--The Rock of Gibraltar--Tiresome
Repetition--“The Queen's Chair”--Serenity Conquered--Curiosities of
the Secret Caverns--Personnel of Gibraltar--Some Odd Characters
--A Private Frolic in Africa--Bearding a Moorish Garrison (without loss
of life)--Vanity Rebuked--Disembarking in the Empire of Morocco

                              CHAPTER VIII.
The Ancient City of Tangier, Morocco--Strange Sights--A Cradle of
Antiquity--We become Wealthy--How they Rob the Mail in Africa--The Danger
of being Opulent in Morocco

                               CHAPTER IX.
A Pilgrim--in Deadly Peril--How they Mended the Clock--Moorish
Punishments for Crime--Marriage Customs--Looking Several ways for Sunday
--Shrewd, Practice of Mohammedan Pilgrims--Reverence for Cats--Bliss of
being a Consul-General

                                CHAPTER X.
Fourth of July at Sea--Mediterranean Sunset--The “Oracle” is Delivered
of an Opinion--Celebration Ceremonies--The Captain's Speech--France in
Sight--The Ignorant Native--In Marseilles--Another Blunder--Lost in
the Great City--Found Again--A Frenchy Scene

                               CHAPTER XI.
Getting used to it--No Soap--Bill of Fare, Table d'hote--“An American
Sir”--A Curious Discovery--The “Pilgrim” Bird--Strange Companionship
--A Grave of the Living--A Long Captivity--Some of Dumas' Heroes--Dungeon
of the Famous “Iron Mask.”

                               CHAPTER XII.
A Holiday Flight through France--Summer Garb of the Landscape--Abroad
on the Great Plains--Peculiarities of French Cars--French Politeness
American Railway Officials--“Twenty Minutes to Dinner!”--Why there
are no Accidents--The “Old Travellers”--Still on the Wing--Paris at
Last----French Order and Quiet--Place of the Bastile--Seeing the Sights
--A Barbarous Atrocity--Absurd Billiards

                              CHAPTER XIII.
More Trouble--Monsieur Billfinger--Re-Christening the Frenchman--In the
Clutches of a Paris Guide--The International Exposition--Fine Military
Review--Glimpse of the Emperor Napoleon and the Sultan of Turkey

                               CHAPTER XIV.
The Venerable Cathedral of Notre-Dame--Jean Sanspeur's Addition
--Treasures and Sacred Relics--The Legend of the Cross--The Morgue--The
Outrageious 'Can-Can'--Blondin Aflame--The Louvre Palace--The Great Park
--Showy Pageantry--Preservation of Noted Things

                               CHAPTER XV.{{END}})FAF_CAL",
    R"FAF_CAL({{USR_O}}Read and briefly summarize the following public-domain literary excerpt.{{USR_C}}{{AST_O}}CHAPTER XLV.
The Cholera by way of Variety--Hot--Another Outlandish Procession--Pen
and-Ink Photograph of “Jonesborough,” Syria--Tomb of Nimrod, the Mighty
Hunter--The Stateliest Ruin of All--Stepping over the Borders of
Holy-Land--Bathing in the Sources of Jordan--More “Specimen” Hunting
--Ruins of Cesarea--Philippi--“On This Rock Will I Build my Church”--The
People the Disciples Knew--The Noble Steed “Baalbec”--Sentimental Horse
Idolatry of the Arabs

                              CHAPTER XLVI.
Dan--Bashan--Genessaret--A Notable Panorama--Smallness of Palestine
--Scraps of History--Character of the Country--Bedouin Shepherds--Glimpses
of the Hoary Past--Mr. Grimes's Bedouins--A Battle--Ground of Joshua
--That Soldier's Manner of Fighting--Barak's Battle--The Necessity of
Unlearning Some Things--Desolation

                              CHAPTER XLVII.
“Jack's Adventure”--Joseph's Pit--The Story of Joseph--Joseph's
Magnanimity and Esau's--The Sacred Lake of Genessaret--Enthusiasm of the
Pilgrims--Why We did not Sail on Galilee--About Capernaum--Concerning the
Saviour's Brothers and Sisters--Journeying toward Magdela

                             CHAPTER XLVIII.
Curious Specimens of Art and Architecture--Public Reception of the
Pilgrims--Mary Magdalen's House--Tiberias and its Queer Inhabitants
--The Sacred Sea of Galilee--Galilee by Night

                              CHAPTER XLIX.
The Ancient Baths--Ye Apparition--A Distinguished Panorama--The Last
Battle of the Crusades--The Story of the Lord of Kerak--Mount Tabor
--What one Sees from its Top--Memory of a Wonderful Garden--The House of
Deborah the Prophetess

                                CHAPTER L.
Toward Nazareth--Bitten By a Camel--Grotto of the Annunciation, Nazareth
--Noted Grottoes in General--Joseph's Workshop--A Sacred Bowlder
--The Fountain of the Virgin--Questionable Female Beauty
--Literary Curiosities

                               CHAPTER LI.
Boyhood of the Saviour--Unseemly Antics of Sober Pilgrims--Home of the
Witch of Endor--Nain--Profanation--A Popular Oriental Picture--Biblical
Metaphors Becoming steadily More Intelligible--The Shuuem Miracle
--The “Free Son of The Desert”--Ancient Jezrael--Jehu's Achievements
--Samaria and its Famous Siege

                               CHAPTER LII
Curious Remnant of the Past--Shechem--The Oldest “First Family” on Earth
--The Oldest Manuscript Extant--The Genuine Tomb of Joseph--Jacob's Well
--Shiloh--Camping with the Arabs--Jacob's Ladder--More Desolation{{END}})FAF_CAL",
    R"FAF_CAL({{USR_O}}Inspect `tasks.py` and explain its control flow.{{USR_C}}{{AST_O}}{{THK_O}}Let's inspect lines from `tasks.py` with sed.{{THK_C}}{{TC_O}}bash{{TC_ARGS}}{"command": "nl -ba tasks.py | sed -n '120,220p'"}{{TC_C}}{{END}}{{TR_O}}f'generator in task {self!r} with {result!r}')
                self._loop.call_soon(
                    self.__step, new_exc, context=self._context)
            else:
                # Yielding something else is an error.
                new_exc = RuntimeError(f'Task got bad yield: {result!r}')
                self._loop.call_soon(
                    self.__step, new_exc, context=self._context)
        finally:
            self = None  # Needed to break cycles when an exception occurs.

    def __wakeup(self, future):
        futures.future_discard_from_awaited_by(future, self)
        try:
            future.result()
        except BaseException as exc:
            # This may also be a cancellation.
            self.__step(exc)
        else:
            # Don't pass the value of `future.result()` explicitly,
            # as `Future.__iter__` and `Future.__await__` don't need it.
            # If we call `__step(value, None)` instead of `__step()`,
            # Python eval loop would use `.send(value)` method call,
            # instead of `__next__()`, which is slower for futures
            # that return non-generator iterators from their `__iter__`.
            self.__step()
        self = None  # Needed to break cycles when an exception occurs.


_PyTask = Task


try:
    import _asyncio
except ImportError:
    pass
else:
    # _CTask is needed for tests.
    Task = _CTask = _asyncio.Task


def create_task(coro, **kwargs):
    """Schedule the execution of a coroutine object in a spawn task.

    Return a Task object.
    """
    loop = events.get_running_loop()
    return loop.create_task(coro, **kwargs)


# wait() and as_completed() similar to those in PEP 3148.

FIRST_COMPLETED = concurrent.futures.FIRST_COMPLETED
FIRST_EXCEPTION = concurrent.futures.FIRST_EXCEPTION
ALL_COMPLETED = concurrent.futures.ALL_COMPLETED


async def wait(fs, *, timeout=None, return_when=ALL_COMPLETED):
    """Wait for the Futures or Tasks given by fs to complete.

    The fs iterable must not be empty.

    Returns two sets of Future: (done, pending).

    Usage:

        done, pending = await asyncio.wait(fs)

    Note: This does not raise TimeoutError! Futures that aren't done
    when the timeout occurs are returned in the second set.
    """
    if futures.isfuture(fs) or coroutines.iscoroutine(fs):
        raise TypeError(f"expect a list of futures, not {type(fs).__name__}")
    if not fs:
        raise ValueError('Set of Tasks/Futures is empty.'){{TR_C}}{{AST_O}}The excerpt implements the core state transitions and error handling for `tasks.py`.{{END}})FAF_CAL",
    R"FAF_CAL({{USR_O}}Inspect `queues.py` and explain its control flow.{{USR_C}}{{AST_O}}{{THK_O}}Let's inspect lines from `queues.py` with sed.{{THK_C}}{{TC_O}}bash{{TC_ARGS}}{"command": "nl -ba queues.py | sed -n '120,220p'"}{{TC_C}}{{END}}{{TR_O}}async def put(self, item):
        """Put an item into the queue.

        Put an item into the queue. If the queue is full, wait until a free
        slot is available before adding item.

        Raises QueueShutDown if the queue has been shut down.
        """
        while self.full():
            if self._is_shutdown:
                raise QueueShutDown
            putter = self._get_loop().create_future()
            self._putters.append(putter)
            try:
                await putter
            except:
                putter.cancel()  # Just in case putter is not done yet.
                try:
                    # Clean self._putters from canceled putters.
                    self._putters.remove(putter)
                except ValueError:
                    # The putter could be removed from self._putters by a
                    # previous get_nowait call or a shutdown call.
                    pass
                if not self.full() and not putter.cancelled():
                    # We were woken up by get_nowait(), but can't take
                    # the call.  Wake up the next in line.
                    self._wakeup_next(self._putters)
                raise
        return self.put_nowait(item)

    def put_nowait(self, item):
        """Put an item into the queue without blocking.

        If no free slot is immediately available, raise QueueFull.

        Raises QueueShutDown if the queue has been shut down.
        """
        if self._is_shutdown:
            raise QueueShutDown
        if self.full():
            raise QueueFull
        self._put(item)
        self._unfinished_tasks += 1
        self._finished.clear()
        self._wakeup_next(self._getters)

    async def get(self):
        """Remove and return an item from the queue.

        If queue is empty, wait until an item is available.

        Raises QueueShutDown if the queue has been shut down and is empty,
        or if the queue has been shut down immediately.
        """
        while self.empty():
            if self._is_shutdown and self.empty():
                raise QueueShutDown
            getter = self._get_loop().create_future()
            self._getters.append(getter)
            try:
                await getter
            except:
                getter.cancel()  # Just in case getter is not done yet.
                try:
                    # Clean self._getters from canceled getters.
                    self._getters.remove(getter){{TR_C}}{{AST_O}}The excerpt implements the core state transitions and error handling for `queues.py`.{{END}})FAF_CAL",
    R"FAF_CAL({{USR_O}}Inspect `base_events.py` and explain its control flow.{{USR_C}}{{AST_O}}{{THK_O}}Let's inspect lines from `base_events.py` with sed.{{THK_C}}{{TC_O}}bash{{TC_ARGS}}{"command": "nl -ba base_events.py | sed -n '120,220p'"}{{TC_C}}{{END}}{{TR_O}}Any positional arguments after the callback will be passed to
        the callback when it is called.
        """
        if delay is None:
            raise TypeError('delay must not be None')
        timer = self.call_at(self.time() + delay, callback, *args,
                             context=context)
        if timer._source_traceback:
            del timer._source_traceback[-1]
        return timer

    def call_at(self, when, callback, *args, context=None):
        """Like call_later(), but uses an absolute time.

        Absolute time corresponds to the event loop's time() method.
        """
        if when is None:
            raise TypeError("when cannot be None")
        self._check_closed()
        if self._debug:
            self._check_thread()
            self._check_callback(callback, 'call_at')
        timer = events.TimerHandle(when, callback, args, self, context)
        if timer._source_traceback:
            del timer._source_traceback[-1]
        heapq.heappush(self._scheduled, timer)
        timer._scheduled = True
        return timer

    def call_soon(self, callback, *args, context=None):
        """Arrange for a callback to be called as soon as possible.

        This operates as a FIFO queue: callbacks are called in the
        order in which they are registered.  Each callback will be
        called exactly once.

        Any positional arguments after the callback will be passed to
        the callback when it is called.
        """
        self._check_closed()
        if self._debug:
            self._check_thread()
            self._check_callback(callback, 'call_soon')
        handle = self._call_soon(callback, args, context)
        if handle._source_traceback:
            del handle._source_traceback[-1]
        return handle

    def _check_callback(self, callback, method):
        if (coroutines.iscoroutine(callback) or
                coroutines._iscoroutinefunction(callback)):
            raise TypeError(
                f"coroutines cannot be used with {method}()")
        if not callable(callback):
            raise TypeError(
                f'a callable object was expected by {method}(), '
                f'got {callback!r}')

    def _call_soon(self, callback, args, context):
        handle = events.Handle(callback, args, self, context)
        if handle._source_traceback:
            del handle._source_traceback[-1]
        self._ready.append(handle)
        return handle

    def _check_thread(self):{{TR_C}}{{AST_O}}The excerpt implements the core state transitions and error handling for `base_events.py`.{{END}})FAF_CAL",
    R"FAF_CAL({{USR_O}}Inspect `decoder.py` and explain its control flow.{{USR_C}}{{AST_O}}{{THK_O}}Let's inspect lines from `decoder.py` with sed.{{THK_C}}{{TC_O}}bash{{TC_ARGS}}{"command": "nl -ba decoder.py | sed -n '120,220p'"}{{TC_C}}{{END}}{{TR_O}}memo=None, _w=WHITESPACE.match, _ws=WHITESPACE_STR):
    s, end = s_and_end
    pairs = []
    pairs_append = pairs.append
    # Backwards compatibility
    if memo is None:
        memo = {}
    memo_get = memo.setdefault
    # Use a slice to prevent IndexError from being raised, the following
    # check will raise a more specific ValueError if the string is empty
    nextchar = s[end:end + 1]
    # Normally we expect nextchar == '"'
    if nextchar != '"':
        if nextchar in _ws:
            end = _w(s, end).end()
            nextchar = s[end:end + 1]
        # Trivial empty object
        if nextchar == '}':
            if object_pairs_hook is not None:
                result = object_pairs_hook(pairs)
                return result, end + 1
            pairs = {}
            if object_hook is not None:
                pairs = object_hook(pairs)
            return pairs, end + 1
        elif nextchar != '"':
            raise JSONDecodeError(
                "Expecting property name enclosed in double quotes", s, end)
    end += 1
    while True:
        key, end = scanstring(s, end, strict)
        key = memo_get(key, key)
        # To skip some function call overhead we optimize the fast paths where
        # the JSON key separator is ": " or just ":".
        if s[end:end + 1] != ':':
            end = _w(s, end).end()
            if s[end:end + 1] != ':':
                raise JSONDecodeError("Expecting ':' delimiter", s, end)
        end += 1

        try:
            if s[end] in _ws:
                end += 1
                if s[end] in _ws:
                    end = _w(s, end + 1).end()
        except IndexError:
            pass

        try:
            value, end = scan_once(s, end)
        except StopIteration as err:
            raise JSONDecodeError("Expecting value", s, err.value) from None
        pairs_append((key, value))
        try:
            nextchar = s[end]
            if nextchar in _ws:
                end = _w(s, end + 1).end()
                nextchar = s[end]
        except IndexError:
            nextchar = ''
        end += 1

        if nextchar == '}':
            break
        elif nextchar != ',':
            raise JSONDecodeError("Expecting ',' delimiter", s, end - 1)
        comma_idx = end - 1
        end = _w(s, end).end()
        nextchar = s[end:end + 1]
        end += 1
        if nextchar != '"':
            if nextchar == '}':{{TR_C}}{{AST_O}}The excerpt implements the core state transitions and error handling for `decoder.py`.{{END}})FAF_CAL",
    R"FAF_CAL({{USR_O}}Inspect `encoder.py` and explain its control flow.{{USR_C}}{{AST_O}}{{THK_O}}Let's inspect lines from `encoder.py` with sed.{{THK_C}}{{TC_O}}bash{{TC_ARGS}}{"command": "nl -ba encoder.py | sed -n '120,220p'"}{{TC_C}}{{END}}{{TR_O}}self.item_separator = ','
        if default is not None:
            self.default = default

    def default(self, o):
        """Implement this method in a subclass such that it returns
        a serializable object for ``o``, or calls the base implementation
        (to raise a ``TypeError``).

        For example, to support arbitrary iterators, you could
        implement default like this::

            def default(self, o):
                try:
                    iterable = iter(o)
                except TypeError:
                    pass
                else:
                    return list(iterable)
                # Let the base class default method raise the TypeError
                return super().default(o)

        """
        raise TypeError(f'Object of type {o.__class__.__name__} '
                        f'is not JSON serializable')

    def encode(self, o):
        """Return a JSON string representation of a Python data structure.

        >>> from json.encoder import JSONEncoder
        >>> JSONEncoder().encode({"foo": ["bar", "baz"]})
        '{"foo": ["bar", "baz"]}'

        """
        # This is for extremely simple cases and benchmarks.
        if isinstance(o, str):
            if self.ensure_ascii:
                return encode_basestring_ascii(o)
            else:
                return encode_basestring(o)
        # This doesn't pass the iterator directly to ''.join() because the
        # exceptions aren't as detailed.  The list call should be roughly
        # equivalent to the PySequence_Fast that ''.join() would do.
        chunks = self.iterencode(o, _one_shot=True)
        if not isinstance(chunks, (list, tuple)):
            chunks = list(chunks)
        return ''.join(chunks)

    def iterencode(self, o, _one_shot=False):
        """Encode the given object and yield each string
        representation as available.

        For example::

            for chunk in JSONEncoder().iterencode(bigobject):
                mysocket.write(chunk)

        """
        if self.check_circular:
            markers = {}
        else:
            markers = None
        if self.ensure_ascii:
            _encoder = encode_basestring_ascii
        else:
            _encoder = encode_basestring

        def floatstr(o, allow_nan=self.allow_nan,
                _repr=float.__repr__, _inf=INFINITY, _neginf=-INFINITY):
            # Check for specials.  Note that this type of test is processor{{TR_C}}{{AST_O}}The excerpt implements the core state transitions and error handling for `encoder.py`.{{END}})FAF_CAL",
    R"FAF_CAL({{USR_O}}Inspect `server.py` and explain its control flow.{{USR_C}}{{AST_O}}{{THK_O}}Let's inspect lines from `server.py` with sed.{{THK_C}}{{TC_O}}bash{{TC_ARGS}}{"command": "nl -ba server.py | sed -n '120,220p'"}{{TC_C}}{{END}}{{TR_O}}return
            method = getattr(self, mname)
            method()
            self.wfile.flush() #actually send the response if not already done.
        except TimeoutError as e:
            #a read or a write timed out.  Discard this connection
            self.log_error("Request timed out: %r", e)
            self.close_connection = True
            return

    def handle(self):
        """Handle multiple requests if necessary."""
        self.close_connection = True

        self.handle_one_request()
        while not self.close_connection:
            self.handle_one_request()

    def send_error(self, code, message=None, explain=None):
        """Send and log an error reply.

        Arguments are
        * code:    an HTTP error code
                   3 digits
        * message: a simple optional 1 line reason phrase.
                   *( HTAB / SP / VCHAR / %x80-FF )
                   defaults to short entry matching the response code
        * explain: a detailed message defaults to the long entry
                   matching the response code.

        This sends an error response (so it must be called before any
        output has been generated), logs the error, and finally sends
        a piece of HTML explaining the error to the user.

        """

        try:
            shortmsg, longmsg = self.responses[code]
        except KeyError:
            shortmsg, longmsg = '???', '???'
        if message is None:
            message = shortmsg
        if explain is None:
            explain = longmsg
        self.log_error("code %d, message %s", code, message)
        self.send_response(code, message)
        self.send_header('Connection', 'close')

        # Message body is omitted for cases described in:
        #  - RFC7230: 3.3. 1xx, 204(No Content), 304(Not Modified)
        #  - RFC7231: 6.3.6. 205(Reset Content)
        body = None
        if (code >= 200 and
            code not in (HTTPStatus.NO_CONTENT,
                         HTTPStatus.RESET_CONTENT,
                         HTTPStatus.NOT_MODIFIED)):
            # HTML encode to prevent Cross Site Scripting attacks
            # (see bug #1100201)
            content = (self.error_message_format % {
                'code': code,
                'message': html.escape(message, quote=False),
                'explain': html.escape(explain, quote=False)
            })
            body = content.encode('UTF-8', 'replace'){{TR_C}}{{AST_O}}The excerpt implements the core state transitions and error handling for `server.py`.{{END}})FAF_CAL",
    R"FAF_CAL({{USR_O}}Inspect `argparse.py` and explain its control flow.{{USR_C}}{{AST_O}}{{THK_O}}Let's inspect lines from `argparse.py` with sed.{{THK_C}}{{TC_O}}bash{{TC_ARGS}}{"command": "nl -ba argparse.py | sed -n '120,220p'"}{{TC_C}}{{END}}{{TR_O}}'true or store const may be more appropriate')
        if const is not None and nargs != OPTIONAL:
            raise ValueError('nargs must be %r to supply const' % OPTIONAL)
        super(_StoreAction, self).__init__(
            option_strings=option_strings,
            dest=dest,
            nargs=nargs,
            const=const,
            default=default,
            type=type,
            choices=choices,
            required=required,
            help=help,
            metavar=metavar,
            deprecated=deprecated)

    def __call__(self, parser, namespace, values, option_string=None):
        setattr(namespace, self.dest, values)


class _StoreConstAction(Action):

    def __init__(self,
                 option_strings,
                 dest,
                 const=None,
                 default=None,
                 required=False,
                 help=None,
                 metavar=None,
                 deprecated=False):
        super(_StoreConstAction, self).__init__(
            option_strings=option_strings,
            dest=dest,
            nargs=0,
            const=const,
            default=default,
            required=required,
            help=help,
            deprecated=deprecated)

    def __call__(self, parser, namespace, values, option_string=None):
        setattr(namespace, self.dest, self.const)


class _StoreTrueAction(_StoreConstAction):

    def __init__(self,
                 option_strings,
                 dest,
                 default=False,
                 required=False,
                 help=None,
                 deprecated=False):
        super(_StoreTrueAction, self).__init__(
            option_strings=option_strings,
            dest=dest,
            const=True,
            deprecated=deprecated,
            required=required,
            help=help,
            default=default)


class _StoreFalseAction(_StoreConstAction):

    def __init__(self,
                 option_strings,
                 dest,
                 default=True,
                 required=False,
                 help=None,
                 deprecated=False):
        super(_StoreFalseAction, self).__init__(
            option_strings=option_strings,
            dest=dest,
            const=False,
            default=default,
            required=required,
            help=help,
            deprecated=deprecated)


class _AppendAction(Action):

    def __init__(self,
                 option_strings,
                 dest,{{TR_C}}{{AST_O}}The excerpt implements the core state transitions and error handling for `argparse.py`.{{END}})FAF_CAL",
    R"FAF_CAL({{USR_O}}Inspect `__init__.py` and explain its control flow.{{USR_C}}{{AST_O}}{{THK_O}}Let's inspect lines from `__init__.py` with sed.{{THK_C}}{{TC_O}}bash{{TC_ARGS}}{"command": "nl -ba __init__.py | sed -n '120,220p'"}{{TC_C}}{{END}}{{TR_O}}# sys._getframe is not defined (Jython for example) or sys._getframe is not
    # defined for arguments greater than 0 (IronPython), or where the user has
    # specified a particular module.
    if module is None:
        try:
            module = _sys._getframemodulename(1) or '__main__'
        except AttributeError:
            try:
                module = _sys._getframe(1).f_globals.get('__name__', '__main__')
            except (AttributeError, ValueError):
                pass
    if module is not None:
        result.__module__ = module

    return result


########################################################################
###  Counter
########################################################################

def _count_elements(mapping, iterable):
    'Tally elements from the iterable.'
    mapping_get = mapping.get
    for elem in iterable:
        mapping[elem] = mapping_get(elem, 0) + 1

try:                                    # Load C helper function if available
    from _collections import _count_elements
except ImportError:
    pass

class Counter(dict):
    '''Dict subclass for counting hashable items.  Sometimes called a bag
    or multiset.  Elements are stored as dictionary keys and their counts
    are stored as dictionary values.

    When constructed from a Mapping or Counter, the original object's
    values will be used as the initial counts.

    >>> c = Counter('abcdeabcdabcaba')  # count elements from a string

    >>> c.most_common(3)                # three most common elements
    [('a', 5), ('b', 4), ('c', 3)]
    >>> sorted(c)                       # list all unique elements
    ['a', 'b', 'c', 'd', 'e']
    >>> ''.join(sorted(c.elements()))   # list elements with repetitions
    'aaaaabbbbcccdde'
    >>> sum(c.values())                 # total of all counts
    15

    >>> c['a']                          # count of letter 'a'
    5
    >>> for elem in 'shazam':           # update counts from an iterable
    ...     c[elem] += 1                # by adding 1 to each element's count
    >>> c['a']                          # now there are seven 'a'
    7
    >>> del c['b']                      # remove all 'b'
    >>> c['b']                          # now there are zero 'b'
    0

    >>> d = Counter('simsalabim')       # make another counter
    >>> c.update(d)                     # add in the second counter
    >>> c['a']                          # now there are nine 'a'
    9
{{TR_C}}{{AST_O}}The excerpt implements the core state transitions and error handling for `__init__.py`.{{END}})FAF_CAL",
    R"FAF_CAL({{USR_O}}Inspect `parse.py` and explain its control flow.{{USR_C}}{{AST_O}}{{THK_O}}Let's inspect lines from `parse.py` with sed.{{THK_C}}{{TC_O}}bash{{TC_ARGS}}{"command": "nl -ba parse.py | sed -n '120,220p'"}{{TC_C}}{{END}}{{TR_O}}"characters under NFKC normalization")

def _check_bracketed_netloc(netloc):
    # Note that this function must mirror the splitting
    # done in NetlocResultMixins._hostinfo().
    hostname_and_port = netloc.rpartition('@')[2]
    before_bracket, have_open_br, bracketed = hostname_and_port.partition('[')
    if have_open_br:
        # No data is allowed before a bracket.
        if before_bracket:
            raise ValueError("Invalid IPv6 URL")
        hostname, _, port = bracketed.partition(']')
        # No data is allowed after the bracket but before the port delimiter.
        if port and not port.startswith(":"):
            raise ValueError("Invalid IPv6 URL")
    else:
        hostname, _, port = hostname_and_port.partition(':')
    _check_bracketed_host(hostname)

# Valid bracketed hosts are defined in
# https://www.rfc-editor.org/rfc/rfc3986#page-49 and https://url.spec.whatwg.org/
def _check_bracketed_host(hostname):
    if hostname.startswith(('v', 'V')):
        if not re.match(r"\A[vV][a-fA-F0-9]+\..+\z", hostname):
            raise ValueError(f"IPvFuture address is invalid")
    else:
        ip = ipaddress.ip_address(hostname) # Throws Value Error if not IPv6 or IPv4
        if isinstance(ip, ipaddress.IPv4Address):
            raise ValueError(f"An IPv4 address cannot be in brackets")

# typed=True avoids BytesWarnings being emitted during cache key
# comparison since this API supports both bytes and str input.
@functools.lru_cache(typed=True)
def urlsplit(url, scheme='', allow_fragments=True):
    """Parse a URL into 5 components:
    <scheme>://<netloc>/<path>?<query>#<fragment>

    The result is a named 5-tuple with fields corresponding to the
    above. It is either a SplitResult or SplitResultBytes object,
    depending on the type of the url parameter.

    The username, password, hostname, and port sub-components of netloc
    can also be accessed as attributes of the returned object.

    The scheme argument provides the default value of the scheme
    component when no scheme is found in url.

    If allow_fragments is False, no attempt is made to separate the
    fragment component from the previous component, which can be either
    path or query.

    Note that % escapes are not expanded.
    """

    url, scheme, _coerce_result = _coerce_args(url, scheme)
    scheme, netloc, url, query, fragment = _urlsplit(url, scheme, allow_fragments)
    v = SplitResult(scheme or '', netloc or '', url, query or '', fragment or ''){{TR_C}}{{AST_O}}The excerpt implements the core state transitions and error handling for `parse.py`.{{END}})FAF_CAL",
    R"FAF_CAL({{USR_O}}Inspect `subprocess.py` and explain its control flow.{{USR_C}}{{AST_O}}{{THK_O}}Let's inspect lines from `subprocess.py` with sed.{{THK_C}}{{TC_O}}bash{{TC_ARGS}}{"command": "nl -ba subprocess.py | sed -n '120,220p'"}{{TC_C}}{{END}}{{TR_O}}if pass_fds and not close_fds:
                warnings.warn("pass_fds overriding close_fds.", RuntimeWarning)
                close_fds = True
            if startupinfo is not None:
                raise ValueError("startupinfo is only supported on Windows "
                                 "platforms")
            if creationflags != 0:
                raise ValueError("creationflags is only supported on Windows "
                                 "platforms")

        self.args = args
        self.stdin = None
        self.stdout = None
        self.stderr = None
        self.pid = None
        self.returncode = None
        self.encoding = encoding
        self.errors = errors
        self.pipesize = pipesize

        # Validate the combinations of text and universal_newlines
        if (text is not None and universal_newlines is not None
            and bool(universal_newlines) != bool(text)):
            raise SubprocessError('Cannot disambiguate when both text '
                                  'and universal_newlines are supplied but '
                                  'different. Pass one or the other.')

        self.text_mode = encoding or errors or text or universal_newlines
        if self.text_mode and encoding is None:
            self.encoding = encoding = _text_encoding()

        # How long to resume waiting on a child after the first ^C.
        # There is no right value for this.  The purpose is to be polite
        # yet remain good for interactive users trying to exit a tool.
        self._sigint_wait_secs = 0.25  # 1/xkcd221.getRandomNumber()

        self._closed_child_pipe_fds = False

        if self.text_mode:
            if bufsize == 1:
                line_buffering = True
                # Use the default buffer size for the underlying binary streams
                # since they don't support line buffering.
                bufsize = -1
            else:
                line_buffering = False

        if process_group is None:
            process_group = -1  # The internal APIs are int-only

        gid = None
        if group is not None:
            if not hasattr(os, 'setregid'):
                raise ValueError("The 'group' parameter is not supported on the "
                                 "current platform")

            elif isinstance(group, str):
                try:
                    import grp
                except ImportError:
                    raise ValueError("The group parameter cannot be a string "{{TR_C}}{{AST_O}}The excerpt implements the core state transitions and error handling for `subprocess.py`.{{END}})FAF_CAL",
    R"FAF_CAL({{USR_O}}Inspect `csv.py` and explain its control flow.{{USR_C}}{{AST_O}}{{THK_O}}Let's inspect lines from `csv.py` with sed.{{THK_C}}{{TC_O}}bash{{TC_ARGS}}{"command": "nl -ba csv.py | sed -n '120,220p'"}{{TC_C}}{{END}}{{TR_O}}d[key] = self.restval
        return d

    __class_getitem__ = classmethod(types.GenericAlias)


class DictWriter:
    def __init__(self, f, fieldnames, restval="", extrasaction="raise",
                 dialect="excel", *args, **kwds):
        if fieldnames is not None and iter(fieldnames) is fieldnames:
            fieldnames = list(fieldnames)
        self.fieldnames = fieldnames    # list of keys for the dict
        self.restval = restval          # for writing short dicts
        extrasaction = extrasaction.lower()
        if extrasaction not in ("raise", "ignore"):
            raise ValueError("extrasaction (%s) must be 'raise' or 'ignore'"
                             % extrasaction)
        self.extrasaction = extrasaction
        self.writer = writer(f, dialect, *args, **kwds)

    def writeheader(self):
        header = dict(zip(self.fieldnames, self.fieldnames))
        return self.writerow(header)

    def _dict_to_list(self, rowdict):
        if self.extrasaction == "raise":
            wrong_fields = rowdict.keys() - self.fieldnames
            if wrong_fields:
                raise ValueError("dict contains fields not in fieldnames: "
                                 + ", ".join([repr(x) for x in wrong_fields]))
        return (rowdict.get(key, self.restval) for key in self.fieldnames)

    def writerow(self, rowdict):
        return self.writer.writerow(self._dict_to_list(rowdict))

    def writerows(self, rowdicts):
        return self.writer.writerows(map(self._dict_to_list, rowdicts))

    __class_getitem__ = classmethod(types.GenericAlias)


class Sniffer:
    '''
    "Sniffs" the format of a CSV file (i.e. delimiter, quotechar)
    Returns a Dialect object.
    '''
    def __init__(self):
        # in case there is more than one possible delimiter
        self.preferred = [',', '\t', ';', ' ', ':']


    def sniff(self, sample, delimiters=None):
        """
        Returns a dialect (or None) corresponding to the sample

        If several delimiters fit the sample equally well, the
        delimiters listed in the preferred attribute are preferred, in
        that order, no matter how many times each of them occurs.
        """

        sample = sample.replace('\r\n', '\n').replace('\r', '\n')

        quotechar, doublequote, delimiter, skipinitialspace = \
                   self._guess_quote_and_delimiter(sample, delimiters)
        if not delimiter:
            delimiter, skipinitialspace = self._guess_delimiter(sample,{{TR_C}}{{AST_O}}The excerpt implements the core state transitions and error handling for `csv.py`.{{END}})FAF_CAL",
    R"FAF_CAL({{USR_O}}Inspect `dataclasses.py` and explain its control flow.{{USR_C}}{{AST_O}}{{THK_O}}Let's inspect lines from `dataclasses.py` with sed.{{THK_C}}{{TC_O}}bash{{TC_ARGS}}{"command": "nl -ba dataclasses.py | sed -n '120,220p'"}{{TC_C}}{{END}}{{TR_O}}# variable set to 3).
    if f.default is MISSING and f.default_factory is MISSING:
        # There's no default, and no default_factory, just output the
        # variable name and type.
        default = ''
    elif f.default is not MISSING:
        # There's a default, this will be the name that's used to look
        # it up.
        default = f'=__dataclass_dflt_{f.name}__'
    elif f.default_factory is not MISSING:
        # There's a factory function.  Set a marker.
        default = '=__dataclass_HAS_DEFAULT_FACTORY__'
    return f'{f.name}{default}'


def _init_fn(fields, std_fields, kw_only_fields, frozen, has_post_init,
             self_name, func_builder, slots):
    # fields contains both real fields and InitVar pseudo-fields.

    # Make sure we don't have fields without defaults following fields
    # with defaults.  This actually would be caught when exec-ing the
    # function source code, but catching it here gives a better error
    # message, and future-proofs us in case we build up the function
    # using ast.

    seen_default = None
    for f in std_fields:
        # Only consider the non-kw-only fields in the __init__ call.
        if f.init:
            if not (f.default is MISSING and f.default_factory is MISSING):
                seen_default = f
            elif seen_default:
                raise TypeError(f'non-default argument {f.name!r} '
                                f'follows default argument {seen_default.name!r}')

    annotation_fields = [f.name for f in fields if f.init]

    locals = {'__dataclass_HAS_DEFAULT_FACTORY__': _HAS_DEFAULT_FACTORY,
              '__dataclass_builtins_object__': object}

    body_lines = []
    for f in fields:
        line = _field_init(f, frozen, locals, self_name, slots)
        # line is None means that this field doesn't require
        # initialization (it's a pseudo-field).  Just skip it.
        if line:
            body_lines.append(line)

    # Does this class have a post-init function?
    if has_post_init:
        params_str = ','.join(f.name for f in fields
                              if f._field_type is _FIELD_INITVAR)
        body_lines.append(f'  {self_name}.{_POST_INIT_NAME}({params_str})')

    # If no body lines, use 'pass'.
    if not body_lines:
        body_lines = ['  pass']

    _init_params = [_init_param(f) for f in std_fields]
    if kw_only_fields:
        # Add the keyword-only args.  Because the * can only be added if{{TR_C}}{{AST_O}}The excerpt implements the core state transitions and error handling for `dataclasses.py`.{{END}})FAF_CAL",
    R"FAF_CAL({{USR_O}}Review `runtime/kv_page_pool.cpp` for correctness and edge cases.{{USR_C}}{{AST_O}}{{TC_O}}read_file{{TC_ARGS}}{"path": "runtime/kv_page_pool.cpp", "start": 1, "end": 80}{{TC_C}}{{END}}{{TR_O}}#include "runtime/kv_page_pool.hpp"

#include "common/check.hpp"
#include "common/hip_check.hpp"

#include <algorithm>
#include <cstring>

namespace faf::runtime {

namespace {

constexpr size_t kPageAlign = 256;

size_t align_up(size_t v, size_t a = kPageAlign) { return (v + a - 1) / a * a; }

size_t act_elem_bytes(kernels::Act act) {
    FAF_CHECK(act == kernels::Act::BF16 || act == kernels::Act::F32, "KvPagePool: unsupported activation dtype ",
                (int)act);
    return act == kernels::Act::F32 ? 4 : 2;
}

struct PoolLayout {
    std::vector<size_t> attn_kv_off;
    std::vector<size_t> attn_k_off;
    std::vector<size_t> attn_v_off;
    std::vector<size_t> attn_bk_off;
    size_t mtp_k_off = 0;
    size_t mtp_v_off = 0;
    size_t mtp_bk_off = 0;
    size_t page_bytes = 0;
};

PoolLayout compute_layout(const KvPoolSpec &spec) {
    FAF_CHECK(spec.n_attn_layers >= 1, "KvPagePool: n_attn_layers = ", spec.n_attn_layers, ", expected >= 1");
    FAF_CHECK(spec.W >= 1 && spec.W % kernels::kKv8Block == 0, "KvPagePool: W = ", spec.W,
                ", expected a positive multiple of ", kernels::kKv8Block);
    if (spec.has_qsa) {
        FAF_CHECK(spec.qsa_d >= 8 && spec.qsa_d % 8 == 0, "KvPagePool: qsa_d = ", spec.qsa_d,
                    ", expected a multiple of 8");
        FAF_CHECK(spec.qsa_keys_per_page >= 1, "KvPagePool: qsa_keys_per_page = ", spec.qsa_keys_per_page,
                    ", expected >= 1");
    }
    if (spec.has_mtp) {
        FAF_CHECK(spec.mtp_W >= 1 && spec.mtp_W % kernels::kKv8Block == 0, "KvPagePool: mtp_W = ", spec.mtp_W,
                    ", expected a positive multiple of ", kernels::kKv8Block);
        if (spec.mtp_has_qsa) {
            FAF_CHECK(spec.mtp_qsa_d >= 8 && spec.mtp_qsa_d % 8 == 0, "KvPagePool: mtp_qsa_d = ", spec.mtp_qsa_d,
                        ", expected a multiple of 8");
            FAF_CHECK(spec.qsa_keys_per_page >= 1, "KvPagePool: qsa_keys_per_page = ", spec.qsa_keys_per_page,
                        ", expected >= 1");
        }
    }

    const size_t e = act_elem_bytes(spec.act);
    PoolLayout L;
    size_t cur = 0;

    if (spec.kv_q8) {
        L.attn_kv_off.resize((size_t)spec.n_attn_layers);
        const size_t kv8_sz = kernels::kv8_bytes(kKvPageSize, spec.W);
        for (int i = 0; i < spec.n_attn_layers; ++i) {
            cur = align_up(cur);
            L.attn_kv_off[(size_t)i] = cur;
            cur += kv8_sz;
        }
    } else {{{TR_C}}{{AST_O}}Checked `runtime/kv_page_pool.cpp`; bounds and error checks look consistent.{{END}})FAF_CAL",
    R"FAF_CAL({{USR_O}}Review `serve/prompt_cache.cpp` for correctness and edge cases.{{USR_C}}{{AST_O}}{{TC_O}}read_file{{TC_ARGS}}{"path": "serve/prompt_cache.cpp", "start": 1, "end": 80}{{TC_C}}{{END}}{{TR_O}}#include "serve/prompt_cache.hpp"
#include "serve/log.hpp"
#include "serve/token_prefix.hpp"

#include "common/check.hpp"
#include "common/io.hpp"
#include "formats/faf.hpp"  // faf_hash64

#include <fcntl.h>
#include <linux/fs.h>
#include <sys/ioctl.h>
#include <sys/mman.h>
#include <sys/statvfs.h>
#include <sys/syscall.h>
#include <unistd.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <tuple>

namespace faf {

namespace fs = std::filesystem;

namespace {

constexpr char kMagic[8] = {'S', 'T', 'R', 'X', 'P', 'C', 'C', 'H'};
constexpr uint32_t kVersion = 2;  // 2: delta entries (base_n); version 1 files (no base) are still read
constexpr uint64_t kHeaderBytes = 4096;
// Header (little endian, x86-64 memcpy): 0 magic[8]  8 u32 version  12 u32 kind  16 u64 tokens  24 u64 state bytes
//   32 u64 state offset  40 u64 token hash  48 u64 state hash  56 char fingerprint[192]
//   version 1: 248 u64 header hash (of 0..248)
//   version 2: 248 u64 base_n (0: a whole state; else a delta on the entry of the first base_n tokens)
//              256 u64 header hash (of 0..256)
constexpr size_t kFpAt = 56, kFpBytes = 192, kHeaderHashAtV1 = 248, kBaseAt = 248, kHeaderHashAt = 256;

double now_s() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }

// For log lines: what an entry is.
const char *kind_name(PromptCache::Kind k) {
    return k == PromptCache::Kind::System ? "system-prefix" : k == PromptCache::Kind::Checkpoint ? "checkpoint" : "turn";
}

// For log lines: a duration as "40 s" / "12 min" / "3.5 h".
std::string ago(double seconds) {
    char b[32];
    if (seconds < 120) std::snprintf(b, sizeof b, "%.0f s", seconds);
    else if (seconds < 7200) std::snprintf(b, sizeof b, "%.0f min", seconds / 60);
    else std::snprintf(b, sizeof b, "%.1f h", seconds / 3600);
    return b;
}

constexpr size_t kReleaseChunkBytes = 64ull << 20;  // write_all_releasing: give back a whole chunk of pages at a time
uint64_t align4k(uint64_t x) { return (x + 4095) & ~uint64_t{4095}; }
uint64_t file_total(uint64_t n_tokens, uint64_t state_bytes) { return align4k(kHeaderBytes + n_tokens * 4) + state_bytes; }

void write_all(int fd, const void *p, size_t n, uint64_t at, const std::string &where) {
    io::pwrite_all(fd, p, n, at, where);
}

void read_all(int fd, void *p, size_t n, uint64_t at, const std::string &where) {{{TR_C}}{{AST_O}}Checked `serve/prompt_cache.cpp`; bounds and error checks look consistent.{{END}})FAF_CAL",
    R"FAF_CAL({{USR_O}}Review `serve/memory_plan.cpp` for correctness and edge cases.{{USR_C}}{{AST_O}}{{TC_O}}read_file{{TC_ARGS}}{"path": "serve/memory_plan.cpp", "start": 1, "end": 80}{{TC_C}}{{END}}{{TR_O}}#include "serve/memory_plan.hpp"

#include "common/check.hpp"
#include "serve/log.hpp"

#include <algorithm>
#include <cstdio>

namespace faf {

namespace {

std::string gib(uint64_t bytes) {
    char b[32];
    std::snprintf(b, sizeof b, "%.1f GiB", (double)bytes / (double)(1ull << 30));
    return b;
}

// The largest n (multiple of 1024, <= capacity) whose state fits in `room` bytes; 0 if none does.
int64_t largest_fitting(const MemoryPlanInput &in, uint64_t room) {
    int64_t lo = 0, hi = in.capacity / 1024;  // in units of 1024 tokens
    while (lo < hi) {
        const int64_t mid = (lo + hi + 1) / 2;
        if (in.state_bytes(mid * 1024) <= room) lo = mid;
        else hi = mid - 1;
    }
    return lo * 1024;
}

// "slot-capacity = 262144 (a state 6.8 GiB, ~6.8 GiB less GPU memory)" for the halved and quartered capacities.
std::string capacity_options(const MemoryPlanInput &in) {
    std::string s;
    const uint64_t full = in.state_bytes(in.capacity);
    for (int64_t div : {2, 4}) {
        const int64_t c = in.capacity / div;
        if (c < 4096) break;
        const uint64_t st = in.state_bytes(c);
        // The GPU's KV cache and block keys scale with capacity exactly as the state's do: at least this much less.
        s += std::string(s.empty() ? "" : ", ") + "slot-capacity = " + std::to_string(c) + " (state " + gib(st) + ", at least " +
             gib(full - st) + " less GPU memory)";
    }
    return s;
}

}  // namespace

bool parse_low_memory(const std::string &value) {
    if (value == "fail") return false;
    if (value == "adapt") return true;
    FAF_FAIL("low-memory = '", value, "': expected fail (refuse to start when memory is short) or adapt (turn the "
               "RAM caches down and start)");
}

MemoryPlan plan_memory(const MemoryPlanInput &in) {
    FAF_CHECK(in.mem_available < (1ull << 50), "plan_memory: MemAvailable ", in.mem_available, " bytes, expected < 1 PiB");
    FAF_CHECK(in.capacity >= 1, "plan_memory: capacity ", in.capacity, ", expected >= 1");
    FAF_CHECK((bool)in.state_bytes, "plan_memory: no state_bytes function (the capacity advice needs it)");
    FAF_CHECK(in.ram_margin < (1ull << 50), "plan_memory: RAM margin ", in.ram_margin, " bytes, expected < 1 PiB");
    FAF_CHECK(in.row_cache_rows >= 0 && in.row_cache_min_rows >= 0, "plan_memory: row cache ", in.row_cache_rows,
                " rows, minimum ", in.row_cache_min_rows, " - expected >= 0");{{TR_C}}{{AST_O}}Checked `serve/memory_plan.cpp`; bounds and error checks look consistent.{{END}})FAF_CAL",
    R"FAF_CAL({{USR_O}}Review `serve/output_parser.cpp` for correctness and edge cases.{{USR_C}}{{AST_O}}{{TC_O}}read_file{{TC_ARGS}}{"path": "serve/output_parser.cpp", "start": 1, "end": 80}{{TC_C}}{{END}}{{TR_O}}#include "serve/output_parser.hpp"

#include "common/check.hpp"
#include "serve/log.hpp"
#include "serve/unicode.hpp"

#include <algorithm>

namespace faf {

namespace {

// Length of the longest prefix of s made of whole UTF-8 characters (s is otherwise well-formed).
size_t whole_chars(const std::string &s) {
    const size_t n = s.size();
    for (size_t back = 1; back <= std::min<size_t>(3, n); ++back) {
        const unsigned char c = (unsigned char)s[n - back];
        if ((c & 0xC0) == 0x80) continue;  // continuation byte: keep looking for the lead
        const size_t need = c < 0x80 ? 1 : (c & 0xE0) == 0xC0 ? 2 : (c & 0xF0) == 0xE0 ? 3 : 4;
        return need > back ? n - back : n;
    }
    return n;  // 4+ trailing continuation bytes can't be one character: leave them to fail at decode
}

// Byte offset where s's trailing white space starts (Python isspace), s whole characters.
size_t trailing_ws_start(std::string_view s) {
    while (!s.empty() && static_cast<unsigned char>(s.back()) < 0x80) {
        if (!unicode::python_isspace(s.back())) return s.size();
        s.remove_suffix(1);
    }
    if (s.empty()) return 0;
    const std::vector<uint32_t> cps = unicode::decode_utf8(s, "output text");
    size_t end = 0, at = 0;
    for (uint32_t c : cps) {
        std::string one;
        unicode::append_utf8(one, c);
        at += one.size();
        if (!unicode::python_isspace(c)) end = at;
    }
    return end;
}

void skip_ws(const std::string &s, size_t &i) {
    while (i < s.size() && (s[i] == ' ' || s[i] == '\n' || s[i] == '\t' || s[i] == '\r')) ++i;
}

const json::Value *param_schema(const json::Value *tools, const std::string &fn, const std::string &param) {
    if (!tools || !tools->is_array()) return nullptr;
    for (const json::Value &t : tools->as_array("tools")) {
        const json::Value *f = t.find("function");
        const json::Value *name = f ? f->find("name") : nullptr;
        if (!name || !name->is_string() || name->as_string("name") != fn) continue;
        const json::Value *params = f->find("parameters");
        const json::Value *props = params ? params->find("properties") : nullptr;
        return props ? props->find(param) : nullptr;
    }
    return nullptr;
}

bool is_string_typed(const json::Value *schema) {
    if (!schema) return true;  // not in the schema: keep what the model wrote
    const json::Value *type = schema->find("type");
    if (!type) return false;{{TR_C}}{{AST_O}}Checked `serve/output_parser.cpp`; bounds and error checks look consistent.{{END}})FAF_CAL",
    R"FAF_CAL({{USR_O}}Review `serve/structured_output.cpp` for correctness and edge cases.{{USR_C}}{{AST_O}}{{TC_O}}read_file{{TC_ARGS}}{"path": "serve/structured_output.cpp", "start": 1, "end": 80}{{TC_C}}{{END}}{{TR_O}}#include "serve/structured_output.hpp"

#include "common/check.hpp"

#include <algorithm>

namespace faf {

StructuredOutput::StructuredOutput(std::shared_ptr<grammar::GrammarAutomaton> automaton, const TokenMasker &masker,
                                   const Tokenizer &tokenizer, int32_t think_end, std::vector<int32_t> end_ids,
                                   bool in_content)
    : automaton_(std::move(automaton)), masker_(masker), tokenizer_(tokenizer), think_end_(think_end),
      end_ids_(std::move(end_ids)) {
    FAF_CHECK(automaton_ != nullptr, "StructuredOutput: no grammar automaton (null)");
    FAF_CHECK(!end_ids_.empty(), "StructuredOutput: no end-of-turn tokens given");
    for (int32_t id : end_ids_)
        FAF_CHECK(id >= 0 && id < tokenizer.size() && id < masker.mask_rows(), "StructuredOutput: end-of-turn token ",
                    id, " outside the tokenizer's ", tokenizer.size(), " ids");
    FAF_CHECK(think_end >= 0 && think_end < tokenizer.size(), "StructuredOutput: </think> token ", think_end,
                " outside the tokenizer's ", tokenizer.size(), " ids");
    cursor_ = Cursor{in_content, automaton_->initial()};
}

bool StructuredOutput::allows(const Cursor &at, int32_t token) const {
    const bool is_end = std::find(end_ids_.begin(), end_ids_.end(), token) != end_ids_.end();
    if (!at.content) return !is_end;  // reasoning: anything but the end of the turn
    if (is_end) return automaton_->accepting(at.state);
    if (token < 0 || token >= tokenizer_.size() || tokenizer_.is_added(token)) return false;
    return automaton_->next(at.state, tokenizer_.token_bytes(token)) != grammar::GrammarAutomaton::kDead;
}

StructuredOutput::Cursor StructuredOutput::after(const Cursor &at, int32_t token) const {
    if (!at.content) {
        if (token == think_end_) return Cursor{true, automaton_->initial()};
        return at;
    }
    FAF_CHECK(token >= 0 && token < tokenizer_.size() && !tokenizer_.is_added(token), "StructuredOutput: token ",
                token, " in the answer is not grammar text (a special token the mask should have refused)");
    const int32_t next = automaton_->next(at.state, tokenizer_.token_bytes(token));
    FAF_CHECK(next != grammar::GrammarAutomaton::kDead, "StructuredOutput: token ", token, " ('",
                tokenizer_.token_bytes(token), "') is not allowed by the response format here (",
                automaton_->state_count(), " grammar states) - the mask should have refused it");{{TR_C}}{{AST_O}}Checked `serve/structured_output.cpp`; bounds and error checks look consistent.{{END}})FAF_CAL",
    R"FAF_CAL({{USR_O}}Review `kernels/rope.hip` for correctness and edge cases.{{USR_C}}{{AST_O}}{{TC_O}}read_file{{TC_ARGS}}{"path": "kernels/rope.hip", "start": 1, "end": 80}{{TC_C}}{{END}}{{TR_O}}#include "kernels/rope.hpp"

#include "common/hip_check.hpp"

#include <cmath>
#include <cstdint>

namespace faf::kernels {

std::vector<float> rope_inv_freq(float theta, int64_t rot_dim) {
    FAF_CHECK(std::isfinite(theta) && theta > 1.0f, "rope_inv_freq: theta = ", theta, ", expected finite and > 1");
    FAF_CHECK(rot_dim >= 2 && rot_dim % 2 == 0 && rot_dim <= 4096, "rope_inv_freq: rot_dim = ", rot_dim,
                ", expected even, 2..4096");
    std::vector<float> f((size_t)(rot_dim / 2));
    for (int64_t j = 0; j < rot_dim / 2; ++j)
        f[(size_t)j] = 1.0f / std::pow(theta, (float)(2 * j) / (float)rot_dim);  // FP32 pow + divide, as torch
    return f;
}

YarnRope rope_yarn(float theta, int64_t rot_dim, float factor, int64_t original_max_pos) {
    FAF_CHECK(std::isfinite(factor) && factor > 1.0f && factor <= 64.0f, "rope_yarn: factor = ", factor,
                ", expected finite, > 1 (1 is plain RoPE: use rope_inv_freq) and <= 64");
    FAF_CHECK(original_max_pos >= 64 && original_max_pos <= (1ll << 24), "rope_yarn: original_max_pos = ",
                original_max_pos, ", expected 64..2^24");
    (void)rope_inv_freq(theta, rot_dim);  // the same theta / rot_dim checks as plain RoPE
    const int64_t pairs = rot_dim / 2;
    // The pair index (fractional) at which a pair turns `turns` times over the original positions, in double as
    // transformers computes it: L * theta^(-2j/rot_dim) / (2 pi) = turns  ->  j = rot_dim ln(L / (2 pi turns)) / (2 ln theta).
    const double kPi = 3.14159265358979323846;
    auto pair_at_turns = [&](double turns) {
        return (double)rot_dim * std::log((double)original_max_pos / (turns * 2.0 * kPi)) / (2.0 * std::log((double)theta));
    };
    const double beta_fast = 32.0, beta_slow = 1.0;  // the paper's (and transformers') defaults
    // Ramp ends, rounded outward to whole pairs and clamped to the table.
    const double low = std::max(std::floor(pair_at_turns(beta_fast)), 0.0);
    double high = std::min(std::ceil(pair_at_turns(beta_slow)), (double)(rot_dim - 1));
    if (low == high) high += 0.001;  // as transformers: no zero-width ramp
    FAF_CHECK(high > low, "rope_yarn: ramp [", low, ", ", high, "] is empty - original_max_pos ", original_max_pos,
                " is too short for theta ", theta, " (no pair turns between ", beta_slow, " and ", beta_fast, " times)");
    YarnRope r;
    r.inv_freq.resize((size_t)pairs);
    const float ramp_den = (float)(high - low);{{TR_C}}{{AST_O}}Checked `kernels/rope.hip`; bounds and error checks look consistent.{{END}})FAF_CAL",
    R"FAF_CAL({{USR_O}}Review `CMakeLists.txt` for correctness and edge cases.{{USR_C}}{{AST_O}}{{TC_O}}read_file{{TC_ARGS}}{"path": "CMakeLists.txt", "start": 1, "end": 80}{{TC_C}}{{END}}{{TR_O}}cmake_minimum_required(VERSION 3.28)

# --- toolchain -----------------------------------------------------------------
# Everything here runs before project(): that runs CMake's compiler ABI check, which already compiles and links a
# trivial C++ program with the compiler and flags chosen below.
#
# FAF_ROCM_ROOT: the ROCm install. Its clang compiles host and device alike. Set it with
# -DFAF_ROCM_ROOT=PATH or the FAF_ROCM_ROOT environment variable; defaults to Arch Linux native /opt/rocm.
# The compiler follows from it (lib/llvm/bin/clang++) unless CMAKE_CXX_COMPILER is given.
if(NOT "$ENV{FAF_ROCM_ROOT}" STREQUAL "")
    set(faf_rocm_default "$ENV{FAF_ROCM_ROOT}")
    set(faf_rocm_from "the FAF_ROCM_ROOT environment variable")
elseif(EXISTS "/opt/rocm/include/hip/hip_runtime.h")
    set(faf_rocm_default "/opt/rocm")
    set(faf_rocm_from "native system /opt/rocm")
else()
    set(faf_rocm_default "$ENV{HOME}/tools/therock-tarball/install")
    set(faf_rocm_from "the default")
endif()
set(FAF_ROCM_ROOT "${faf_rocm_default}" CACHE PATH "ROCm install (its clang builds everything)")
if(NOT EXISTS "${FAF_ROCM_ROOT}/include/hip/hip_runtime.h")
    message(FATAL_ERROR "FAF_ROCM_ROOT=${FAF_ROCM_ROOT} (from ${faf_rocm_from} or the cache) has no "
                        "include/hip/hip_runtime.h. Install native Arch Linux packages (pacman -S rocm-hip-sdk) or point at yours with "
                        "-DFAF_ROCM_ROOT=PATH or the FAF_ROCM_ROOT environment variable.")
endif()
# C (only the vendored libwebp decoder, third_party/libwebp): the same clang, never the system cc.
if(NOT DEFINED CACHE{CMAKE_C_COMPILER})
    set(CMAKE_C_COMPILER "${FAF_ROCM_ROOT}/lib/llvm/bin/clang")
endif()
if(NOT DEFINED CACHE{CMAKE_CXX_COMPILER})
    set(CMAKE_CXX_COMPILER "${FAF_ROCM_ROOT}/lib/llvm/bin/clang++")
    if(NOT EXISTS "${CMAKE_CXX_COMPILER}")
        message(FATAL_ERROR "FAF_ROCM_ROOT=${FAF_ROCM_ROOT} has no lib/llvm/bin/clang++")
    endif()
endif()

# Host C++ stdlib: The ROCm clang uses native GCC install libstdc++.
#   FAF_GCC_INSTALL_DIR: the GCC install to use instead (clang --gcc-install-dir), e.g.
#     /usr/lib/gcc/x86_64-pc-linux-gnu/14 - the directory holding that GCC's crtbegin.o.
#   On Arch Linux: native GCC / libstdc++ headers are used directly.
# $CXXFLAGS is kept: a normal CMAKE_CXX_FLAGS set here shadows the cache entry project() fills from it.{{TR_C}}{{AST_O}}Checked `CMakeLists.txt`; bounds and error checks look consistent.{{END}})FAF_CAL",
    R"FAF_CAL({{USR_O}}Summarize this git patch and identify any regression risks.{{USR_C}}{{AST_O}}```diff
commit 3310ad7a2ef084e2483f7465a2846f6f8e0e3da6
Author: cheblan <lminener@gmail.com>
Date:   Tue Dec 22 21:38:13 2026 +0700

    feat(serve): add post-nudge-2 95% self-copy rate fallback to think-loop-abort
---
 tools/test_think_nudge.cpp | 97 ++++++++++++++++++++++++++++++++++++++++++++--
 1 file changed, 94 insertions(+), 3 deletions(-)

diff --git a/tools/test_think_nudge.cpp b/tools/test_think_nudge.cpp
index 4cb3ddc..6ddd1a7 100644
--- a/tools/test_think_nudge.cpp
+++ b/tools/test_think_nudge.cpp
@@ -293,9 +293,9 @@ void test_engine_loop_aborts() {
         ScriptedBackend be(tok.size(), {}, {a_id, b_id});
         Engine::Options opts;
         opts.think_nudge = true;
-        opts.think_nudge_policy.min_tokens = 128;
-        opts.think_nudge_policy.window = 64;
-        opts.think_nudge_policy.min_gap = 128;
+        opts.think_nudge_policy.min_tokens = 256;
+        opts.think_nudge_policy.window = 256;
+        opts.think_nudge_policy.min_gap = 256;
         opts.think_nudge_policy.boundary_wait = 16;
         opts.think_loop_abort = true;
         opts.think_loop_policy = {256, 256, 64, 4, 32};
@@ -347,6 +347,97 @@ void test_engine_loop_aborts() {
                   " comp=", sink->res.completion_tokens);
     }
 
+    // 3. Non-periodic jittered <think> loop (ToolLoopGuard misses it, >=95% post-nudge window_rate catches it).
+    {
+        std::vector<int32_t> jittered;
+        const std::vector<int32_t> base = {a_id, b_id, a_id, b_id, a_id, b_id, a_id, b_id, a_id, b_id,
+                                           a_id, b_id, a_id, b_id, a_id, b_id};
+        for (int blk = 0; blk < 120; ++blk) {
+            jittered.insert(jittered.end(), base.begin(), base.end());
+            jittered.push_back(blk % 2 == 0 ? a_id : ok_id);
+        }
+        // Extra distinct jitter so exact periodicity is broken across the whole sequence.
+        for (size_t i = 0; i < jittered.size(); i += 170) jittered[i] = (i / 170 % 2 == 0) ? ok_id : b_id;
+        ScriptedBackend be(tok.size(), jittered, {a_id, b_id});
+        Engine::Options opts;
+        opts.think_nudge = true;
+        opts.think_nudge_policy.min_tokens = 128;
+        opts.think_nudge_policy.window = 64;
+        opts.think_nudge_policy.min_gap = 128;
+        opts.think_nudge_policy.boundary_wait = 16;
+        opts.think_loop_abort = true;
+        // Set exact min_tokens very high so ONLY the >=95% post-nudge window_rate path can fire!
```{{END}})FAF_CAL",
    R"FAF_CAL({{USR_O}}Summarize this git patch and identify any regression risks.{{USR_C}}{{AST_O}}```diff
commit 408e5232e214c83cc3ac40230e07709a6b7409c4
Author: cheblan <lminener@gmail.com>
Date:   Tue Dec 22 20:58:21 2026 +0700

    feat(serve): add post-nudge-2 exact periodic think-loop-abort and E2E tests
---
 tools/test_think_nudge.cpp | 123 +++++++++++++++++++++++++++++++++++++++++++++
 1 file changed, 123 insertions(+)

diff --git a/tools/test_think_nudge.cpp b/tools/test_think_nudge.cpp
index 283bf70..4cb3ddc 100644
--- a/tools/test_think_nudge.cpp
+++ b/tools/test_think_nudge.cpp
@@ -2,11 +2,15 @@
 // Usage: test_think_nudge [tokenizer.json]
 
 #include "common/check.hpp"
+#include "serve/engine.hpp"
 #include "serve/think_nudge.hpp"
 #include "serve/tool_loop_guard.hpp"
 #include "serve/tokenizer.hpp"
+#include "tools/test_support.hpp"
 
+#include <condition_variable>
 #include <cstdio>
+#include <mutex>
 #include <string>
 #include <vector>
 
@@ -228,6 +232,124 @@ void test_tool_loop_guard() {
     std::printf("test_think_nudge: ToolLoopGuard unit tests passed\n");
 }
 
+void test_engine_loop_aborts() {
+    test_support::TempDir tmp("think_nudge", "e2e");
+    const std::string tok_path = test_support::write_synthetic_tokenizer("think_nudge_e2e");
+    const Tokenizer tok(tok_path);
+    const int32_t ok_id = tok.encode("ok")[0];
+    const int32_t a_id = tok.encode("a")[0];
+    const int32_t b_id = tok.encode("b")[0];
+    const int32_t think_end = tok.id_of("</think>");
+    const int32_t call_begin = tok.id_of("<tool_call>");
+    FAF_CHECK(ok_id >= 0 && a_id >= 0 && b_id >= 0 && think_end >= 0 && call_begin >= 0,
+              "synthetic tokenizer missing required tokens");
+
+    struct LoopSink final : GenerationSink {
+        std::mutex mu;
+        std::condition_variable cv;
+        bool done = false;
+        int tool_calls = 0;
+        GenerationResult res;
+        void on_start() override {}
+        void on_events(std::vector<OutputEvent> &e) override {
+            std::lock_guard<std::mutex> lk(mu);
+            for (const auto &ev : e)
+                if (ev.kind == OutputEvent::Kind::ToolCall || ev.kind == OutputEvent::Kind::ToolCallStart ||
+                    ev.kind == OutputEvent::Kind::ToolCallArgs)
+                    ++tool_calls;
+        }
+        void on_done(const GenerationResult &r) override {
+            std::lock_guard<std::mutex> lk(mu);
+            res = r;
+            done = true;
+            cv.notify_all();
+        }
+        bool cancelled() override { return false; }
+    };
+
```{{END}})FAF_CAL",
    R"FAF_CAL({{USR_O}}Summarize this git patch and identify any regression risks.{{USR_C}}{{AST_O}}```diff
commit 128805e82c04bdf2f089fe57ec9d86d6e0780ce0
Author: cheblan <lminener@gmail.com>
Date:   Tue Dec 22 20:01:58 2026 +0700

    feat(serve): add exact periodic tool-loop-guard for open tool calls
---
 tools/test_think_nudge.cpp | 54 ++++++++++++++++++++++++++++++++++++++++++++++
 1 file changed, 54 insertions(+)

diff --git a/tools/test_think_nudge.cpp b/tools/test_think_nudge.cpp
index f306305..283bf70 100644
--- a/tools/test_think_nudge.cpp
+++ b/tools/test_think_nudge.cpp
@@ -3,6 +3,7 @@
 
 #include "common/check.hpp"
 #include "serve/think_nudge.hpp"
+#include "serve/tool_loop_guard.hpp"
 #include "serve/tokenizer.hpp"
 
 #include <cstdio>
@@ -175,6 +176,58 @@ void test_bpe_roundtrip(const std::string &tok_path) {
 
 }  // namespace
 
+void test_tool_loop_guard() {
+    // Detects exact periods L = 1, 7, 40, 256, 512 past min_tokens.
+    for (int64_t L : {1, 7, 40, 256, 512}) {
+        ToolLoopGuard g;
+        bool fired = false;
+        // Prefix of non-periodic noise so we test detection mid-call too.
+        for (int64_t i = 0; i < 300; ++i) {
+            FAF_CHECK(!g.observe((int32_t)(100000 + i)), "noise triggered tool loop guard for L=", L);
+        }
+        const int64_t need = std::max<int64_t>(1024, 4 * L);
+        for (int64_t i = 0; i < 300 + need + 128; ++i) {
+            const int32_t tok = (int32_t)(10 + (i % L));
+            if (g.observe(tok)) {
+                fired = true;
+                FAF_CHECK(g.period() == L || L % g.period() == 0, "unexpected period ", g.period(), " for L=", L);
+                FAF_CHECK(g.tokens() >= 1536, "fired before min_tokens for L=", L);
+                break;
+            }
+        }
+        FAF_CHECK(fired, "ToolLoopGuard failed to detect exact loop for L=", L);
+    }
+
+    // Near-periodic boilerplate (e.g. repeated unit tests / JSON objects with 1 varying token per block) must NOT fire.
+    {
+        ToolLoopGuard g;
+        for (int64_t block = 0; block < 200; ++block) {
+            for (int64_t j = 0; j < 39; ++j) {
+                FAF_CHECK(!g.observe((int32_t)(500 + j)), "boilerplate false positive on constant token");
+            }
+            FAF_CHECK(!g.observe((int32_t)(90000 + block)), "boilerplate false positive on varying token");
+        }
+    }
+
+    // reset() clears state cleanly between consecutive tool calls.
+    {
+        ToolLoopGuard g;
+        for (int64_t i = 0; i < 1400; ++i) FAF_CHECK(!g.observe(42), "must not fire before min_tokens");
```{{END}})FAF_CAL",
    R"FAF_CAL({{USR_O}}Summarize this git patch and identify any regression risks.{{USR_C}}{{AST_O}}```diff
commit e2e02eb8dae777ab197bc47a21e52a7b7d56645d
Author: Cheblan <51453856+Cheblan@users.noreply.github.com>
Date:   Sun Dec 20 16:12:56 2026 +0700

    refactor(code): rename internal strix namespace, macros, and CMake targets to faf (#128)
---
 runtime/kv_page_pool.cpp   | 66 +++++++++++++++++++++++-----------------------
 serve/output_parser.cpp    | 10 +++----
 tools/test_think_nudge.cpp | 60 ++++++++++++++++++++---------------------
 3 files changed, 68 insertions(+), 68 deletions(-)

diff --git a/runtime/kv_page_pool.cpp b/runtime/kv_page_pool.cpp
index e2378e4..5c7b43f 100644
--- a/runtime/kv_page_pool.cpp
+++ b/runtime/kv_page_pool.cpp
@@ -6,7 +6,7 @@
 #include <algorithm>
 #include <cstring>
 
-namespace strix::runtime {
+namespace faf::runtime {
 
 namespace {
 
@@ -15,7 +15,7 @@ constexpr size_t kPageAlign = 256;
 size_t align_up(size_t v, size_t a = kPageAlign) { return (v + a - 1) / a * a; }
 
 size_t act_elem_bytes(kernels::Act act) {
-    STRIX_CHECK(act == kernels::Act::BF16 || act == kernels::Act::F32, "KvPagePool: unsupported activation dtype ",
+    FAF_CHECK(act == kernels::Act::BF16 || act == kernels::Act::F32, "KvPagePool: unsupported activation dtype ",
                 (int)act);
     return act == kernels::Act::F32 ? 4 : 2;
 }
@@ -32,22 +32,22 @@ struct PoolLayout {
 };
 
 PoolLayout compute_layout(const KvPoolSpec &spec) {
-    STRIX_CHECK(spec.n_attn_layers >= 1, "KvPagePool: n_attn_layers = ", spec.n_attn_layers, ", expected >= 1");
-    STRIX_CHECK(spec.W >= 1 && spec.W % kernels::kKv8Block == 0, "KvPagePool: W = ", spec.W,
+    FAF_CHECK(spec.n_attn_layers >= 1, "KvPagePool: n_attn_layers = ", spec.n_attn_layers, ", expected >= 1");
+    FAF_CHECK(spec.W >= 1 && spec.W % kernels::kKv8Block == 0, "KvPagePool: W = ", spec.W,
                 ", expected a positive multiple of ", kernels::kKv8Block);
     if (spec.has_qsa) {
-        STRIX_CHECK(spec.qsa_d >= 8 && spec.qsa_d % 8 == 0, "KvPagePool: qsa_d = ", spec.qsa_d,
+        FAF_CHECK(spec.qsa_d >= 8 && spec.qsa_d % 8 == 0, "KvPagePool: qsa_d = ", spec.qsa_d,
                     ", expected a multiple of 8");
-        STRIX_CHECK(spec.qsa_keys_per_page >= 1, "KvPagePool: qsa_keys_per_page = ", spec.qsa_keys_per_page,
+        FAF_CHECK(spec.qsa_keys_per_page >= 1, "KvPagePool: qsa_keys_per_page = ", spec.qsa_keys_per_page,
                     ", expected >= 1");
     }
     if (spec.has_mtp) {
```{{END}})FAF_CAL",
    R"FAF_CAL({{USR_O}}Summarize this git patch and identify any regression risks.{{USR_C}}{{AST_O}}```diff
commit 77edbdad97fca4a12b74d4632dd8055fdf2772eb
Author: Dmitry Tretyakov <trdimads@gmail.com>
Date:   Sun Dec 20 02:13:59 2026 -0500

    perf(serve): bound stop searches in Mistral tool calls (#120)
---
 serve/output_parser.cpp | 6 ++++--
 1 file changed, 4 insertions(+), 2 deletions(-)

diff --git a/serve/output_parser.cpp b/serve/output_parser.cpp
index 73ebcf1..321626d 100644
--- a/serve/output_parser.cpp
+++ b/serve/output_parser.cpp
@@ -465,11 +465,13 @@ bool OutputParser::feed(int32_t id, std::vector<OutputEvent> &out) {
                 call_body_.clear();
                 return stopped_;
             }
+            const size_t previous = call_body_.size();
             call_body_ += bytes;
             size_t earliest = std::string::npos;
             for (const auto &s : cfg_.stop) {
-                if (s.empty()) continue;
-                const size_t pos = call_body_.find(s);
+                // A new match must include an appended byte, possibly across the token boundary.
+                const size_t start = previous - std::min(previous, s.size() - 1);
+                const size_t pos = call_body_.find(s, start);
                 if (pos < earliest) earliest = pos;
             }
             if (earliest != std::string::npos) {
```{{END}})FAF_CAL",
    R"FAF_CAL({{USR_O}}Summarize this git patch and identify any regression risks.{{USR_C}}{{AST_O}}```diff
commit 68312736b035b5dd721f2d9d02c604b1692276d7
Author: Dmitry Tretyakov <trdimads@gmail.com>
Date:   Sun Dec 20 02:13:50 2026 -0500

    perf(serve): skip previously checked whitespace and stop prefixes (#118)
---
 serve/output_parser.cpp | 24 ++++++++++++++++++++----
 1 file changed, 20 insertions(+), 4 deletions(-)

diff --git a/serve/output_parser.cpp b/serve/output_parser.cpp
index d25527f..73ebcf1 100644
--- a/serve/output_parser.cpp
+++ b/serve/output_parser.cpp
@@ -23,7 +23,12 @@ size_t whole_chars(const std::string &s) {
 }
 
 // Byte offset where s's trailing white space starts (Python isspace), s whole characters.
-size_t trailing_ws_start(const std::string &s) {
+size_t trailing_ws_start(std::string_view s) {
+    while (!s.empty() && static_cast<unsigned char>(s.back()) < 0x80) {
+        if (!unicode::python_isspace(s.back())) return s.size();
+        s.remove_suffix(1);
+    }
+    if (s.empty()) return 0;
     const std::vector<uint32_t> cps = unicode::decode_utf8(s, "output text");
     size_t end = 0, at = 0;
     for (uint32_t c : cps) {
@@ -282,11 +287,15 @@ void OutputParser::add(Channel &c, const std::string &bytes, std::vector<OutputE
         if (whole.empty()) return;
         c.started = true;
     }
+    const size_t previous = c.pending.size();
     c.pending += whole;
     if (stopped && !cfg_.stop.empty()) {
         size_t hit = std::string::npos;
-        for (const std::string &s : cfg_.stop)
-            if (const size_t at = c.pending.find(s); at < hit) hit = at, stop_hit_ = s;
+        for (const std::string &s : cfg_.stop) {
+            // No complete match in the previous buffer. A new one can straddle the append.
+            const size_t start = previous - std::min(previous, s.size() - 1);
+            if (const size_t at = c.pending.find(s, start); at < hit) hit = at, stop_hit_ = s;
+        }
         if (hit != std::string::npos) {
             c.pending.erase(hit);
             release(c, out, true);
@@ -299,7 +308,13 @@ void OutputParser::add(Channel &c, const std::string &bytes, std::vector<OutputE
     size_t cut = c.pending.size();
     if (stopped && max_stop_ > 1) cut -= std::min(cut, max_stop_ - 1);
     while (cut > 0 && cut < c.pending.size() && ((unsigned char)c.pending[cut] & 0xC0) == 0x80) --cut;
-    const size_t keep = cfg_.trim_ws ? trailing_ws_start(c.pending.substr(0, cut)) : cut;
+    size_t keep = cut;
+    if (cfg_.trim_ws) {
```{{END}})FAF_CAL",
    R"FAF_CAL({{USR_O}}Summarize this git patch and identify any regression risks.{{USR_C}}{{AST_O}}```diff
commit 5e4758291db4a4903b31a70d04efc047a96ea8ed
Author: Dmitry Tretyakov <trdimads@gmail.com>
Date:   Sun Dec 20 02:13:37 2026 -0500

    perf(kv): reuse exact page hashes across prefill chunks (#115)
---
 runtime/kv_page_pool.cpp | 14 +++++++++++++-
 1 file changed, 13 insertions(+), 1 deletion(-)

diff --git a/runtime/kv_page_pool.cpp b/runtime/kv_page_pool.cpp
index d7114aa..e2378e4 100644
--- a/runtime/kv_page_pool.cpp
+++ b/runtime/kv_page_pool.cpp
@@ -139,6 +139,7 @@ KvPagePool::KvPagePool(const KvPoolSpec &spec, int64_t pool_capacity_tokens, boo
     lru_next_.assign((size_t)total_pages_, -1);
     in_lru_.assign((size_t)total_pages_, 0);
     chain_hash_.assign((size_t)total_pages_, 0);
+    parent_hash_.assign((size_t)total_pages_, 0);
     page_index_.assign((size_t)total_pages_, -1);
     page_tokens_.resize((size_t)total_pages_);
     for (int64_t i = 0; i < total_pages_; ++i) {
@@ -188,6 +189,7 @@ void KvPagePool::invalidate_page_locked(int32_t pid) {
             if (v.empty()) prefix_map_.erase(it);
         }
         chain_hash_[(size_t)pid] = 0;
+        parent_hash_[(size_t)pid] = 0;
         page_index_[(size_t)pid] = -1;
         page_tokens_[(size_t)pid].clear();
     }
@@ -309,12 +311,22 @@ uint64_t KvPagePool::publish_pages(const std::vector<int32_t> &block_table, cons
     uint64_t h = 0;
     for (int64_t k = 0; k < n_complete_pages; ++k) {
         const int32_t *ptok = tokens + k * kKvPageSize;
-        h = hash_page(h, ptok);
         const int32_t pid = block_table[(size_t)k];
+        // Each aligned prefill chunk republishes earlier pages. Reuse the result only for identical hash inputs.
+        const auto &saved = page_tokens_[(size_t)pid];
+        if (chain_hash_[(size_t)pid] != 0 && page_index_[(size_t)pid] == (int32_t)k &&
+            parent_hash_[(size_t)pid] == h && saved.size() == (size_t)kKvPageSize &&
+            std::memcmp(saved.data(), ptok, (size_t)kKvPageSize * sizeof(int32_t)) == 0) {
+            h = chain_hash_[(size_t)pid];
+            continue;
+        }
+        const uint64_t parent = h;
+        h = hash_page(parent, ptok);
         if (chain_hash_[(size_t)pid] == h && page_index_[(size_t)pid] == (int32_t)k) continue;
         if (find_page_locked(h, (int32_t)k, ptok) >= 0) continue;
         invalidate_page_locked(pid);
         chain_hash_[(size_t)pid] = h;
+        parent_hash_[(size_t)pid] = parent;
         page_index_[(size_t)pid] = (int32_t)k;
```{{END}})FAF_CAL",
    R"FAF_CAL({{USR_O}}Summarize this git patch and identify any regression risks.{{USR_C}}{{AST_O}}```diff
commit e89e6ffd40f7c46f9c6eef83585808fc0a9262f1
Author: cheblan <lminener@gmail.com>
Date:   Fri Dec 18 11:41:03 2026 +0700

    fix(mistral5): fix reasoning_effort mapping and prevent [TOOL_CALLS]/[/THINK] leakage
---
 serve/output_parser.cpp | 1 +
 1 file changed, 1 insertion(+)

diff --git a/serve/output_parser.cpp b/serve/output_parser.cpp
index 35c1925..d25527f 100644
--- a/serve/output_parser.cpp
+++ b/serve/output_parser.cpp
@@ -432,6 +432,7 @@ bool OutputParser::feed(int32_t id, std::vector<OutputEvent> &out) {
             phase_ = Phase::Reasoning;
             return false;
         }
+        if (is_mistral5_ && id == think_end_) return false;
         if (id == call_begin_ && structure && !prose) {  // held content stays held
             phase_ = Phase::Call;
             call_body_.clear();
```{{END}})FAF_CAL",
    R"FAF_CAL({{USR_O}}Summarize this git patch and identify any regression risks.{{USR_C}}{{AST_O}}```diff
commit a64320d0b661e0eb903c481340bacbb1ed5e27ed
Author: cheblan <lminener@gmail.com>
Date:   Fri Dec 18 10:17:38 2026 +0700

    fix(serve): align Mistral 5 chat template and OutputParser with InstructTokenizerV15
---
 serve/output_parser.cpp | 2 +-
 1 file changed, 1 insertion(+), 1 deletion(-)

diff --git a/serve/output_parser.cpp b/serve/output_parser.cpp
index b2c6311..35c1925 100644
--- a/serve/output_parser.cpp
+++ b/serve/output_parser.cpp
@@ -183,7 +183,7 @@ OutputParser::OutputParser(const Tokenizer &tok, Config cfg)
       think_end_(is_mistral5_ ? tok.id_of("[/THINK]") : tok.id_of("</think>")),
       call_begin_(is_mistral5_ ? tok.id_of("[TOOL_CALLS]") : tok.id_of("<tool_call>")),
       call_end_(is_mistral5_ ? -1 : tok.id_of("</tool_call>")),
-      phase_(cfg_.thinking ? Phase::Reasoning : Phase::Content), rng_(cfg_.id_seed) {
+      phase_((cfg_.thinking && !is_mistral5_) ? Phase::Reasoning : Phase::Content), rng_(cfg_.id_seed) {
     for (const std::string &s : cfg_.stop) {
         STRIX_CHECK(!s.empty() && json::valid_utf8(s), "OutputParser: stop strings must be non-empty UTF-8");
         max_stop_ = std::max(max_stop_, s.size());
```{{END}})FAF_CAL",
    R"FAF_CAL({{USR_O}}Summarize this git patch and identify any regression risks.{{USR_C}}{{AST_O}}```diff
commit 937013326f868586b8ab4b47c0b9d6540c8aa43b
Author: cheblan <lminener@gmail.com>
Date:   Fri Dec 18 07:56:00 2026 +0700

    feat(mistral5): shared BF16 KvPagePool (2M) + PromptCache + COW + snapshot delta
---
 runtime/kv_page_pool.cpp | 8 ++++++--
 1 file changed, 6 insertions(+), 2 deletions(-)

diff --git a/runtime/kv_page_pool.cpp b/runtime/kv_page_pool.cpp
index 50754b2..d7114aa 100644
--- a/runtime/kv_page_pool.cpp
+++ b/runtime/kv_page_pool.cpp
@@ -38,6 +38,8 @@ PoolLayout compute_layout(const KvPoolSpec &spec) {
     if (spec.has_qsa) {
         STRIX_CHECK(spec.qsa_d >= 8 && spec.qsa_d % 8 == 0, "KvPagePool: qsa_d = ", spec.qsa_d,
                     ", expected a multiple of 8");
+        STRIX_CHECK(spec.qsa_keys_per_page >= 1, "KvPagePool: qsa_keys_per_page = ", spec.qsa_keys_per_page,
+                    ", expected >= 1");
     }
     if (spec.has_mtp) {
         STRIX_CHECK(spec.mtp_W >= 1 && spec.mtp_W % kernels::kKv8Block == 0, "KvPagePool: mtp_W = ", spec.mtp_W,
@@ -45,6 +47,8 @@ PoolLayout compute_layout(const KvPoolSpec &spec) {
         if (spec.mtp_has_qsa) {
             STRIX_CHECK(spec.mtp_qsa_d >= 8 && spec.mtp_qsa_d % 8 == 0, "KvPagePool: mtp_qsa_d = ", spec.mtp_qsa_d,
                         ", expected a multiple of 8");
+            STRIX_CHECK(spec.qsa_keys_per_page >= 1, "KvPagePool: qsa_keys_per_page = ", spec.qsa_keys_per_page,
+                        ", expected >= 1");
         }
     }
 
@@ -76,7 +80,7 @@ PoolLayout compute_layout(const KvPoolSpec &spec) {
 
     if (spec.has_qsa) {
         L.attn_bk_off.resize((size_t)spec.n_attn_layers);
-        const size_t bk_sz = (size_t)kKvPageQsaBlocks * (size_t)spec.qsa_d * e;
+        const size_t bk_sz = (size_t)spec.qsa_keys_per_page * (size_t)spec.qsa_d * e;
         for (int i = 0; i < spec.n_attn_layers; ++i) {
             cur = align_up(cur);
             L.attn_bk_off[(size_t)i] = cur;
@@ -93,7 +97,7 @@ PoolLayout compute_layout(const KvPoolSpec &spec) {
         L.mtp_v_off = cur;
         cur += mtp_kv_sz;
         if (spec.mtp_has_qsa) {
-            const size_t mtp_bk_sz = (size_t)kKvPageQsaBlocks * (size_t)spec.mtp_qsa_d * e;
+            const size_t mtp_bk_sz = (size_t)spec.qsa_keys_per_page * (size_t)spec.mtp_qsa_d * e;
             cur = align_up(cur);
             L.mtp_bk_off = cur;
             cur += mtp_bk_sz;
```{{END}})FAF_CAL",
    R"FAF_CAL({{USR_O}}Summarize this git patch and identify any regression risks.{{USR_C}}{{AST_O}}```diff
commit 2fa27de48bda60e10213b421c2bf2506b68ff820
Author: cheblan <lminener@gmail.com>
Date:   Fri Dec 18 07:10:37 2026 +0700

    fix(mistral5): deterministic topk ties, Tekken CJK/O(L log L) BPE, chat_template plain spans, parser & im_start
---
 serve/output_parser.cpp | 24 +++++++++++++++++++++---
 1 file changed, 21 insertions(+), 3 deletions(-)

diff --git a/serve/output_parser.cpp b/serve/output_parser.cpp
index cf8b0c1..b2c6311 100644
--- a/serve/output_parser.cpp
+++ b/serve/output_parser.cpp
@@ -389,7 +389,7 @@ int OutputParser::heading_levels_above() const {
     return above;
 }
 
-bool OutputParser::flush_mistral5_call(std::vector<OutputEvent> &out) {
+bool OutputParser::flush_mistral5_call(std::vector<OutputEvent> &out, bool at_finish) {
     if (ToolCallOut call; json::valid_utf8(call_body_) && parse_mistral5_tool_call(call_body_, call)) {
         if (call.id.empty()) call.id = new_call_id();
         release(content_, out, true);
@@ -397,7 +397,11 @@ bool OutputParser::flush_mistral5_call(std::vector<OutputEvent> &out) {
         ++tool_calls_;
         return true;
     }
-    add(content_, "[TOOL_CALLS]" + call_body_, out, &stopped_);
+    if (at_finish) {
+        dropped_call_ = true;
+    } else {
+        add(content_, "[TOOL_CALLS]" + call_body_, out, &stopped_);
+    }
     return false;
 }
 
@@ -445,6 +449,20 @@ bool OutputParser::feed(int32_t id, std::vector<OutputEvent> &out) {
                 return stopped_;
             }
             call_body_ += bytes;
+            size_t earliest = std::string::npos;
+            for (const auto &s : cfg_.stop) {
+                if (s.empty()) continue;
+                const size_t pos = call_body_.find(s);
+                if (pos < earliest) earliest = pos;
+            }
+            if (earliest != std::string::npos) {
+                call_body_.resize(earliest);
+                flush_mistral5_call(out, true);
+                call_body_.clear();
+                phase_ = Phase::Content;
+                stopped_ = true;
+                return true;
+            }
             return false;
         }
         if (id != call_end_ || !structure) {
@@ -718,7 +736,7 @@ void OutputParser::advance_call(std::vector<OutputEvent> &out) {
 void OutputParser::finish(std::vector<OutputEvent> &out) {
     if (phase_ == Phase::Call) {
         if (is_mistral5_) {
-            flush_mistral5_call(out);
+            flush_mistral5_call(out, true);
             phase_ = Phase::Content;
```{{END}})FAF_CAL",
    R"FAF_CAL({{USR_O}}Summarize this git patch and identify any regression risks.{{USR_C}}{{AST_O}}```diff
commit 57662768efdfb6eccd0f81a9f3604548ea0978bb
Author: cheblan <lminener@gmail.com>
Date:   Fri Dec 18 04:14:27 2026 +0700

    feat(mistral5): wire Mistral5 chat template, output parser, backend, and server
---
 serve/output_parser.cpp | 85 ++++++++++++++++++++++++++++++++++++++++---------
 1 file changed, 70 insertions(+), 15 deletions(-)

diff --git a/serve/output_parser.cpp b/serve/output_parser.cpp
index 48f3c28..cf8b0c1 100644
--- a/serve/output_parser.cpp
+++ b/serve/output_parser.cpp
@@ -152,9 +152,38 @@ bool parse_tool_call(const std::string &body, const json::Value *tools, ToolCall
     return true;
 }
 
+bool parse_mistral5_tool_call(const std::string &body, ToolCallOut &out) {
+    const size_t args_pos = body.find("[ARGS]");
+    if (args_pos == std::string::npos) return false;
+    std::string left = body.substr(0, args_pos);
+    std::string right = body.substr(args_pos + 6);
+    const size_t cid_pos = left.find("[CALL_ID]");
+    ToolCallOut call;
+    if (cid_pos != std::string::npos) {
+        call.name = unicode::python_strip(left.substr(0, cid_pos));
+        call.id = unicode::python_strip(left.substr(cid_pos + 9));
+    } else {
+        call.name = unicode::python_strip(left);
+    }
+    if (call.name.empty()) return false;
+    try {
+        json::Value v = json::Value::parse(right);
+        if (!v.is_object()) return false;
+        call.arguments = std::move(v);
+    } catch (...) {
+        return false;
+    }
+    out = std::move(call);
+    return true;
+}
+
 OutputParser::OutputParser(const Tokenizer &tok, Config cfg)
-    : tok_(tok), cfg_(std::move(cfg)), think_end_(tok.id_of("</think>")), call_begin_(tok.id_of("<tool_call>")),
-      call_end_(tok.id_of("</tool_call>")), phase_(cfg_.thinking ? Phase::Reasoning : Phase::Content), rng_(cfg_.id_seed) {
+    : tok_(tok), cfg_(std::move(cfg)), is_mistral5_(tok.is_tekken()),
+      think_begin_(is_mistral5_ ? tok.id_of("[THINK]") : -1),
+      think_end_(is_mistral5_ ? tok.id_of("[/THINK]") : tok.id_of("</think>")),
+      call_begin_(is_mistral5_ ? tok.id_of("[TOOL_CALLS]") : tok.id_of("<tool_call>")),
+      call_end_(is_mistral5_ ? -1 : tok.id_of("</tool_call>")),
+      phase_(cfg_.thinking ? Phase::Reasoning : Phase::Content), rng_(cfg_.id_seed) {
     for (const std::string &s : cfg_.stop) {
         STRIX_CHECK(!s.empty() && json::valid_utf8(s), "OutputParser: stop strings must be non-empty UTF-8");
         max_stop_ = std::max(max_stop_, s.size());
```{{END}})FAF_CAL",
    R"FAF_CAL({{USR_O}}Read this technical reference excerpt from `history.txt`.{{USR_C}}{{AST_O}}in gzipped form into 700 MiB with LZMA. Naturally, the compression
    ratio varied across packages, but this was what we got on average.

    Slackware packages have traditionally had .tgz as the filename suffix,
    which is an abbreviation of .tar.gz. A logical naming for LZMA
    compressed packages was .tlz, being an abbreviation of .tar.lzma.

    At the end of the year 2007, there was no distribution under the
    Tukaani project anymore, but development of LZMA Utils was kept going.
    Still, there were .tlz packages around, because at least Vector Linux
    (a Slackware based distribution) used LZMA for its packages.

    First versions of the modified pkgtools used the LZMA_Alone tool from
    Igor Pavlov's LZMA SDK as is. It was fine, because users wouldn't need
    to interact with LZMA_Alone directly. But people soon wanted to use
    LZMA for other files too, and the interface of LZMA_Alone wasn't
    comfortable for those used to gzip and bzip2.


First steps of LZMA Utils

    The first version of LZMA Utils (4.22.0) included a shell script called
    lzmash. It was a wrapper that had a gzip-like command-line interface. It
    used the LZMA_Alone tool from LZMA SDK to do all the real work. zgrep,
    zdiff, and related scripts from gzip were adapted to work with LZMA and
    were part of the first LZMA Utils release too.

    LZMA Utils 4.22.0 included also lzmadec, which was a small (less than
    10 KiB) decoder-only command-line tool. It was written on top of the
    decoder-only C code found from the LZMA SDK. lzmadec was convenient in
    situations where LZMA_Alone (a few hundred KiB) would be too big.

    lzmash and lzmadec were written by Lasse Collin.


Second generation

    The lzmash script was an ugly and not very secure hack. The last
    version of LZMA Utils to use lzmash was 4.27.1.

    LZMA Utils 4.32.0beta1 introduced a new lzma command-line tool written
    by Ville Koskinen. It was written in C++, and used the encoder and
    decoder from C++ LZMA SDK with some little modifications. This tool
    replaced both the lzmash script and the LZMA_Alone command-line tool
    in LZMA Utils.

    Introducing this new tool caused some temporary incompatibilities,
    because the LZMA_Alone executable was simply named lzma like the new
    command-line tool, but they had a completely different command-line
    interface. The file format was still the same.

    Lasse wrote liblzmadec, which was a small decoder-only library based
    on the C code found from LZMA SDK. liblzmadec had an API similar to{{END}})FAF_CAL",
    R"FAF_CAL({{USR_O}}Read this technical reference excerpt from `history.txt`.{{USR_C}}{{AST_O}}because the LZMA_Alone executable was simply named lzma like the new
    command-line tool, but they had a completely different command-line
    interface. The file format was still the same.

    Lasse wrote liblzmadec, which was a small decoder-only library based
    on the C code found from LZMA SDK. liblzmadec had an API similar to
    zlib, although there were some significant differences, which made it
    non-trivial to use it in some applications designed for zlib and
    libbzip2.

    The lzmadec command-line tool was converted to use liblzmadec.

    Alexandre Sauvé helped converting the build system to use GNU
    Autotools. This made it easier to test for certain less portable
    features needed by the new command-line tool.

    Since the new command-line tool never got completely finished (for
    example, it didn't support the LZMA_OPT environment variable), the
    intent was to not call 4.32.x stable. Similarly, liblzmadec wasn't
    polished, but appeared to work well enough, so some people started
    using it too.

    Because the development of the third generation of LZMA Utils was
    delayed considerably (3-4 years), the 4.32.x branch had to be kept
    maintained. It got some bug fixes now and then, and finally it was
    decided to call it stable, although most of the missing features were
    never added.


File format problems

    The file format used by LZMA_Alone was primitive. It was designed with
    embedded systems in mind, and thus provided only a minimal set of
    features. The two biggest problems for non-embedded use were the lack
    of magic bytes and an integrity check.

    Igor and Lasse started developing a new file format with some help
    from Ville Koskinen. Also Mark Adler, Mikko Pouru, H. Peter Anvin,
    and Lars Wirzenius helped with some minor things at some point of the
    development. Designing the new format took quite a long time (actually,
    too long a time would be a more appropriate expression). It was mostly
    because Lasse was quite slow at getting things done due to personal
    reasons.

    Originally the new format was supposed to use the same .lzma suffix
    that was already used by the old file format. Switching to the new
    format wouldn't have caused much trouble when the old format wasn't
    used by many people. But since the development of the new format took
    such a long time, the old format got quite popular, and it was decided
    that the new file format must use a different suffix.

    It was decided to use .xz as the suffix of the new file format. The{{END}})FAF_CAL",
    R"FAF_CAL({{USR_O}}Read this technical reference excerpt from `history.txt`.{{USR_C}}{{AST_O}}format wouldn't have caused much trouble when the old format wasn't
    used by many people. But since the development of the new format took
    such a long time, the old format got quite popular, and it was decided
    that the new file format must use a different suffix.

    It was decided to use .xz as the suffix of the new file format. The
    first stable .xz file format specification was finally released in
    December 2008. In addition to fixing the most obvious problems of
    the old .lzma format, the .xz format added some new features like
    support for multiple filters (compression algorithms), filter chaining
    (like piping on the command line), and limited random-access reading.

    Currently the primary compression algorithm used in .xz is LZMA2.
    It is an extension on top of the original LZMA to fix some practical
    problems: LZMA2 adds support for flushing the encoder, uncompressed
    chunks, eases stateful decoder implementations, and improves support
    for multithreading. Since LZMA2 is better than the original LZMA, the
    original LZMA is not supported in .xz.


Transition to XZ Utils

    The early versions of XZ Utils were called LZMA Utils. The first
    releases were 4.42.0alphas. They dropped the rest of the C++ LZMA SDK.
    The code was still directly based on LZMA SDK but ported to C and
    converted from a callback API to a stateful API. Later, Igor Pavlov
    made a C version of the LZMA encoder too; these ports from C++ to C
    were independent in LZMA SDK and LZMA Utils.

    The core of the new LZMA Utils was liblzma, a compression library with
    a zlib-like API. liblzma supported both the old and new file format.
    The gzip-like lzma command-line tool was rewritten to use liblzma.

    The new LZMA Utils code base was renamed to XZ Utils when the name
    of the new file format had been decided. The liblzma compression
    library retained its name though, because changing it would have
    caused unnecessary breakage in applications already using the early
    liblzma snapshots.

    The xz command-line tool can emulate the gzip-like lzma tool by
    creating appropriate symlinks (e.g. lzma -> xz). Thus, practically
    all scripts using the lzma tool from LZMA Utils will work as is with
    XZ Utils (and will keep using the old .lzma format). Still, the .lzma
    format is more or less deprecated. XZ Utils will keep supporting it,
    but new applications should use the .xz format, and migrating old
    applications to .xz is often a good idea too.{{END}})FAF_CAL",
    R"FAF_CAL({{USR_O}}Read this technical reference excerpt from `faq.txt`.{{USR_C}}{{AST_O}}practical issues. In context of XZ Utils, LZMA is called LZMA1 to
    emphasize that LZMA is not the same thing as LZMA2. LZMA2 is the
    primary compression algorithm in the .xz file format.


Q:  There are many LZMA related projects. How does XZ Utils relate to them?

A:  7-Zip and LZMA SDK are the original projects. LZMA SDK is roughly
    a subset of the 7-Zip source tree.

    p7zip is 7-Zip's command-line tools ported to POSIX-like systems.

    LZMA Utils provide a gzip-like lzma tool for POSIX-like systems.
    LZMA Utils are based on LZMA SDK. XZ Utils are the successor to
    LZMA Utils.

    There are several other projects using LZMA. Most are more or less
    based on LZMA SDK. See <https://7-zip.org/links.html>.


Q:  Why is liblzma named liblzma if its primary file format is .xz?
    Shouldn't it be e.g. libxz?

A:  When the designing of the .xz format began, the idea was to replace
    the .lzma format and use the same .lzma suffix. It would have been
    quite OK to reuse the suffix when there were very few .lzma files
    around. However, the old .lzma format became popular before the
    new format was finished. The new format was renamed to .xz but the
    name of liblzma wasn't changed.


Q:  Do XZ Utils support the .7z format?

A:  No. Use 7-Zip (Windows) or p7zip (POSIX-like systems) to handle .7z
    files.


Q:  I have many .tar.7z files. Can I convert them to .tar.xz without
    spending hours recompressing the data?

A:  In the "extra" directory, there is a script named 7z2lzma.bash which
    is able to convert some .7z files to the .lzma format (not .xz). It
    needs the 7za (or 7z) command from p7zip. The script may silently
    produce corrupt output if certain assumptions are not met, so
    decompress the resulting .lzma file and compare it against the
    original before deleting the original file!


Q:  I have many .lzma files. Can I quickly convert them to the .xz format?

A:  For now, no. Since XZ Utils supports the .lzma format, it's usually
    not too bad to keep the old files in the old format. If you want to
    do the conversion anyway, you need to decompress the .lzma files and
    then recompress to the .xz format.

    Technically, there is a way to make the conversion relatively fast
    (roughly twice the time that normal decompression takes). Writing
    such a tool would take quite a bit of time though, and would probably
    be useful to only a few people. If you really want such a conversion
    tool, contact Lasse Collin and offer some money.

{{END}})FAF_CAL",
    R"FAF_CAL({{USR_O}}Read this technical reference excerpt from `faq.txt`.{{USR_C}}{{AST_O}}guarantee that XZ Utils isn't affected by any third party patent(s).


Q:  Where can I find documentation about the file format and algorithms?

A:  The .xz format is documented in xz-file-format.txt. It is a container
    format only, and doesn't include descriptions of any non-trivial
    filters.

    Documenting LZMA and LZMA2 is planned, but for now, there is no other
    documentation than the source code. Before you begin, you should know
    the basics of LZ77 and range-coding algorithms. LZMA is based on LZ77,
    but LZMA is a lot more complex. Range coding is used to compress
    the final bitstream like Huffman coding is used in Deflate.


Q:  I cannot find BCJ and BCJ2 filters. Don't they exist in liblzma?

A:  BCJ filter is called "x86" in liblzma. BCJ2 is not included,
    because it requires using more than one encoded output stream.


Q:  I need to use a script that runs "xz -9". On a system with 256 MiB
    of RAM, xz says that it cannot allocate memory. Can I make the
    script work without modifying it?

A:  Set a default memory usage limit for compression. You can do it e.g.
    in a shell initialization script such as ~/.bashrc or /etc/profile:

        XZ_DEFAULTS=--memlimit-compress=150MiB
        export XZ_DEFAULTS

    xz will then scale the compression settings down so that the given
    memory usage limit is not reached. This way xz shouldn't run out
    of memory.

    Check also that memory-related resource limits are high enough.
    On most systems, "ulimit -a" will show the current resource limits.


Q:  How do I create files that can be decompressed with XZ Embedded?

A:  See the documentation in XZ Embedded. In short, something like
    this is a good start:

        xz --check=crc32 --lzma2=preset=6e,dict=64KiB

    Or if a BCJ filter is needed too, e.g. if compressing
    a kernel image for PowerPC:

        xz --check=crc32 --powerpc --lzma2=preset=6e,dict=64KiB

    Adjust the dictionary size to get a good compromise between
    compression ratio and decompressor memory usage. Note that
    in single-call decompression mode of XZ Embedded, a big
    dictionary doesn't increase memory usage.


Q:  How is multi-threaded compression implemented in XZ Utils?

A:  The simplest method is splitting the uncompressed data into blocks
    and compressing them in parallel independent from each other.
    This is currently the only threading method supported in XZ Utils.
    Since the blocks are compressed independently, they can also be
    decompressed independently. Together with the index feature in .xz,{{END}})FAF_CAL",
    R"FAF_CAL({{USR_O}}Read this technical reference excerpt from `faq.txt`.{{USR_C}}{{AST_O}}Match finder parallelization has been in 7-Zip for ages. It doesn't
    affect compression ratio or memory usage significantly. Among the
    three threading methods, only this is useful when compressing small
    files (files that are not significantly bigger than the dictionary).
    Unfortunately this method scales only to about two CPU cores.

    The third method is pigz-style threading (I use that name, because
    pigz <https://www.zlib.net/pigz/> uses that method). It doesn't
    affect compression ratio significantly and scales to many cores.
    The memory usage scales linearly when threads are added. This isn't
    significant with pigz, because Deflate uses only a 32 KiB dictionary,
    but with LZMA2 the memory usage will increase dramatically just like
    with the independent-blocks method. There is also a constant
    computational overhead, which may make pigz-method a bit dull on
    dual-core compared to the parallel match finder method, but with more
    cores the overhead is not a big deal anymore.

    Combining the threading methods will be possible and also useful.
    For example, combining match finder parallelization with pigz-style
    threading or independent-blocks-threading can cut the memory usage
    by 50 %.


Q:  I told xz to use many threads but it is using only one or two
    processor cores. What is wrong?

A:  Since multi-threaded compression is done by splitting the data into
    blocks that are compressed individually, if the input file is too
    small for the block size, then many threads cannot be used. The
    default block size increases when the compression level is
    increased. For example, xz -6 uses 8 MiB LZMA2 dictionary and
    24 MiB blocks, and xz -9 uses 64 MiB LZMA dictionary and 192 MiB
    blocks. If the input file is 100 MiB, xz -6 can use five threads
    of which one will finish quickly as it has only 4 MiB to compress.
    However, for the same file, xz -9 can only use one thread.

    One can adjust block size with --block-size=SIZE but making the
    block size smaller than LZMA2 dictionary is waste of RAM: using
    xz -9 with 6 MiB blocks isn't any better than using xz -6 with
    6 MiB blocks. The default settings use a block size bigger than
    the LZMA2 dictionary size because this was seen as a reasonable
    compromise between RAM usage and compression ratio.

    When decompressing, the ability to use threads depends on how the
    file was created. If it was created in multi-threaded mode then
    it can be decompressed in multi-threaded mode too if there are{{END}})FAF_CAL",
    R"FAF_CAL({{USR_O}}Read this technical reference excerpt from `README`.{{USR_C}}{{AST_O}}multiple compression algorithms, which are called "filters" in the
    context of XZ Utils. The primary filter is currently LZMA2. With
    typical files, XZ Utils create about 30 % smaller files than gzip.

    To ease adapting support for the .xz format into existing applications
    and scripts, the API of liblzma is somewhat similar to the API of the
    popular zlib library. For the same reason, the command-line tool xz
    has a command-line syntax similar to that of gzip.

    When aiming for the highest compression ratio, the LZMA2 encoder uses
    a lot of CPU time and may use, depending on the settings, even
    hundreds of megabytes of RAM. However, in fast modes, the LZMA2 encoder
    competes with bzip2 in compression speed, RAM usage, and compression
    ratio.

    LZMA2 is reasonably fast to decompress. It is a little slower than
    gzip, but a lot faster than bzip2. Being fast to decompress means
    that the .xz format is especially nice when the same file will be
    decompressed very many times (usually on different computers), which
    is the case e.g. when distributing software packages. In such
    situations, it's not too bad if the compression takes some time,
    since that needs to be done only once to benefit many people.

    With some file types, combining (or "chaining") LZMA2 with an
    additional filter can improve the compression ratio. A filter chain may
    contain up to four filters, although usually only one or two are used.
    For example, putting a BCJ (Branch/Call/Jump) filter before LZMA2
    in the filter chain can improve compression ratio of executable files.

    Since the .xz format allows adding new filter IDs, it is possible that
    some day there will be a filter that is, for example, much faster to
    compress than LZMA2 (but probably with worse compression ratio).
    Similarly, it is possible that some day there is a filter that will
    compress better than LZMA2.

    XZ Utils supports multithreaded compression. XZ Utils doesn't support
    multithreaded decompression yet. It has been planned though and taken
    into account when designing the .xz file format. In the future, files
    that were created in threaded mode can be decompressed in threaded
    mode too.


1. Documentation
----------------

1.1. Overall documentation

    README                This file

    INSTALL.generic       Generic install instructions for those not
                          familiar with packages using GNU Autotools
    INSTALL               Installation instructions specific to XZ Utils{{END}})FAF_CAL",
    R"FAF_CAL({{USR_O}}Read this technical reference excerpt from `README`.{{USR_C}}{{AST_O}}packages.


1.2. Documentation for command-line tools

    The command-line tools are documented as man pages. In source code
    releases (and possibly also in some binary packages), the man pages
    are also provided in plain text (ASCII only) format in the directory
    "doc/man" to make the man pages more accessible to those whose
    operating system doesn't provide an easy way to view man pages.


1.3. Documentation for liblzma

    The liblzma API headers include short docs about each function
    and data type as Doxygen tags. These docs should be quite OK as
    a quick reference.

    There are a few example/tutorial programs that should help in
    getting started with liblzma. In the source package the examples
    are in "doc/examples" and in binary packages they may be under
    "examples" in the same directory as this README.

    Since the liblzma API has similarities to the zlib API, some people
    may find it useful to read the zlib docs and tutorial too:

        https://zlib.net/manual.html
        https://zlib.net/zlib_how.html


2. Version numbering
--------------------

    The version number format of XZ Utils is X.Y.ZS:

      - X is the major version. When this is incremented, the library
        API and ABI break.

      - Y is the minor version. It is incremented when new features
        are added without breaking the existing API or ABI. An even Y
        indicates a stable release and an odd Y indicates unstable
        (alpha or beta version).

      - Z is the revision. This has a different meaning for stable and
        unstable releases:

          * Stable: Z is incremented when bugs get fixed without adding
            any new features. This is intended to be convenient for
            downstream distributors that want bug fixes but don't want
            any new features to minimize the risk of introducing new bugs.

          * Unstable: Z is just a counter. API or ABI of features added
            in earlier unstable releases having the same X.Y may break.

      - S indicates stability of the release. It is missing from the
        stable releases, where Y is an even number. When Y is odd, S
        is either "alpha" or "beta" to make it very clear that such
        versions are not stable releases. The same X.Y.Z combination is
        not used for more than one stability level, i.e. after X.Y.Zalpha,
        the next version can be X.Y.(Z+1)beta but not X.Y.Zbeta.


3. Reporting bugs
-----------------

    Naturally it is easiest for me if you already know what causes the{{END}})FAF_CAL",
    R"FAF_CAL({{USR_O}}Read this technical reference excerpt from `README`.{{USR_C}}{{AST_O}}report. If the application leaves a coredump, get a backtrace
         using gdb:
           $ gdb /path/to/app-binary   # Load the app to the debugger.
           (gdb) core core   # Open the coredump.
           (gdb) bt   # Print the backtrace. Copy & paste to bug report.
           (gdb) quit   # Quit gdb.

    Report your bug via email or IRC (see Contact information below).
    Don't send core dump files or any executables. If you have a small
    example file(s) (total size less than 256 KiB), please include
    it/them as an attachment. If you have bigger test files, put them
    online somewhere and include a URL to the file(s) in the bug report.

    Always include the exact version number of XZ Utils in the bug report.
    If you are using a snapshot from the git repository, use "git describe"
    to get the exact snapshot version. If you are using XZ Utils shipped
    in an operating system distribution, mention the distribution name,
    distribution version, and exact xz package version; if you cannot
    repeat the bug with the code compiled from unpatched source code,
    you probably need to report a bug to your distribution's bug tracking
    system.


4. Translations
---------------

    The xz command line tool and all man pages can be translated.
    The translations are handled via the Translation Project. If you
    wish to help translating xz, please join the Translation Project:

        https://translationproject.org/html/translators.html

    Updates to translations won't be accepted by methods that bypass
    the Translation Project because there is a risk of duplicate work:
    translation updates made in the xz repository aren't seen by the
    translators in the Translation Project. If you have found bugs in
    a translation, please report them to the Language-Team address
    which can be found near the beginning of the PO file.

    If you find language problems in the original English strings,
    feel free to suggest improvements. Ask if something is unclear.


4.1. Testing translations

    Testing can be done by installing xz into a temporary directory.

    If building from Git repository (not tarball), generate the
    Autotools files:

        ./autogen.sh

    Create a subdirectory for the build files. The tmp-build directory
    can be deleted after testing.

        mkdir tmp-build
        cd tmp-build
        ../configure --disable-shared --enable-debug --prefix=$PWD/inst

    Edit the .po file in the po directory. Then build and install to
    the "tmp-build/inst" directory, and use translations.bash to see{{END}})FAF_CAL",
    R"FAF_CAL({{USR_O}}Read this technical reference excerpt from `xz-file-format.txt`.{{USR_C}}{{AST_O}}Special thanks for helping with this document goes to
        Ville Koskinen. Thanks for helping with this document goes to
        Mark Adler, H. Peter Anvin, Mikko Pouru, and Lars Wirzenius.

        This document has been put into the public domain.


0.2. Getting the Latest Version

        The latest official version of this document can be downloaded
        from <https://tukaani.org/xz/xz-file-format.txt>.

        Specific versions of this document have a filename
        xz-file-format-X.Y.Z.txt where X.Y.Z is the version number.
        For example, the version 1.0.0 of this document is available
        at <https://tukaani.org/xz/xz-file-format-1.0.0.txt>.


0.3. Version History

        Version   Date          Description

        1.2.1     2024-04-08    The URLs of this specification and
                                XZ Utils were changed back to the
                                original ones in Sections 0.2 and 7.

        1.2.0     2024-01-19    Added RISC-V filter and updated URLs in
                                Sections 0.2 and 7. The URL of this
                                specification was changed.

        1.1.0     2022-12-11    Added ARM64 filter and clarified 32-bit
                                ARM endianness in Section 5.3.2,
                                language improvements in Section 5.4

        1.0.4     2009-08-27    Language improvements in Sections 1.2,
                                2.1.1.2, 3.1.1, 3.1.2, and 5.3.1

        1.0.3     2009-06-05    Spelling fixes in Sections 5.1 and 5.4

        1.0.2     2009-06-04    Typo fixes in Sections 4 and 5.3.1

        1.0.1     2009-06-01    Typo fix in Section 0.3 and minor
                                clarifications to Sections 2, 2.2,
                                3.3, 4.4, and 5.3.2

        1.0.0     2009-01-14    The first official version


1. Conventions

        The key words "MUST", "MUST NOT", "REQUIRED", "SHOULD",
        "SHOULD NOT", "RECOMMENDED", "MAY", and "OPTIONAL" in this
        document are to be interpreted as described in [RFC-2119].

        Indicating a warning means displaying a message, returning
        appropriate exit status, or doing something else to let the
        user know that something worth warning occurred. The operation
        SHOULD still finish if a warning is indicated.

        Indicating an error means displaying a message, returning
        appropriate exit status, or doing something else to let the
        user know that something prevented successfully finishing the{{END}})FAF_CAL",
    R"FAF_CAL({{USR_O}}Read this technical reference excerpt from `xz-file-format.txt`.{{USR_C}}{{AST_O}}2.1.2.4. Footer Magic Bytes

        As the last step of the decoding process, the decoder MUST
        verify the existence of Footer Magic Bytes. If they don't
        match, an error MUST be indicated.

            Using a C array and ASCII:
            const uint8_t FOOTER_MAGIC[2] = { 'Y', 'Z' };

            In hexadecimal:
            59 5A

        The primary reason to have Footer Magic Bytes is to make
        it easier to detect incomplete files quickly, without
        uncompressing. If the file does not end with Footer Magic Bytes
        (excluding Stream Padding described in Section 2.2), it cannot
        be undamaged, unless someone has intentionally appended garbage
        after the end of the Stream.


2.2. Stream Padding

        Only the decoders that support decoding of concatenated Streams
        MUST support Stream Padding.

        Stream Padding MUST contain only null bytes. To preserve the
        four-byte alignment of consecutive Streams, the size of Stream
        Padding MUST be a multiple of four bytes. Empty Stream Padding
        is allowed. If these requirements are not met, the decoder MUST
        indicate an error.

        Note that non-empty Stream Padding is allowed at the end of the
        file; there doesn't need to be a new Stream after non-empty
        Stream Padding. This can be convenient in certain situations
        [GNU-tar].

        The possibility of Stream Padding MUST be taken into account
        when designing an application that parses Streams backwards,
        and the application supports concatenated Streams.


3. Block

        +==============+=================+===============+=======+
        | Block Header | Compressed Data | Block Padding | Check |
        +==============+=================+===============+=======+


3.1. Block Header

        +-------------------+-------------+=================+
        | Block Header Size | Block Flags | Compressed Size |
        +-------------------+-------------+=================+

             +===================+======================+
        ---> | Uncompressed Size | List of Filter Flags |
             +===================+======================+

             +================+--+--+--+--+
        ---> | Header Padding |   CRC32   |
             +================+--+--+--+--+


3.1.1. Block Header Size

        This field overlaps with the Index Indicator field (see
        Section 4.1).

        This field contains the size of the Block Header field,
        including the Block Header Size field itself. Valid values are{{END}})FAF_CAL",
    R"FAF_CAL({{USR_O}}Read this technical reference excerpt from `xz-file-format.txt`.{{USR_C}}{{AST_O}}offsets that are multiples of four bytes.

        Some filters, for example LZMA2, can be configured to take
        advantage of specified alignment of input data. Note that
        taking advantage of aligned input can be beneficial also when
        a filter is not the first filter in the chain. For example,
        if you compress PowerPC executables, you may want to use the
        PowerPC filter and chain that with the LZMA2 filter. Because
        not only the input but also the output alignment of the PowerPC
        filter is four bytes, it is now beneficial to set LZMA2
        settings so that the LZMA2 encoder can take advantage of its
        four-byte-aligned input data.

        The output of the last filter in the chain is stored to the
        Compressed Data field, which is is guaranteed to be aligned
        to a multiple of four bytes relative to the beginning of the
        Stream. This can increase
          - speed, if the filtered data is handled multiple bytes at
            a time by the filter-specific encoder and decoder,
            because accessing aligned data in computer memory is
            usually faster; and
          - compression ratio, if the output data is later compressed
            with an external compression tool.


5.2. Security

        If filters would be allowed to be chained freely, it would be
        possible to create malicious files, that would be very slow to
        decode. Such files could be used to create denial of service
        attacks.

        Slow files could occur when multiple filters are chained:

            v   Compressed input data
            |   Filter 1 decoder (last filter)
            |   Filter 0 decoder (non-last filter)
            v   Uncompressed output data

        The decoder of the last filter in the chain produces a lot of
        output from little input. Another filter in the chain takes the
        output of the last filter, and produces very little output
        while consuming a lot of input. As a result, a lot of data is
        moved inside the filter chain, but the filter chain as a whole
        gets very little work done.

        To prevent this kind of slow files, there are restrictions on
        how the filters can be chained. These restrictions MUST be
        taken into account when designing new filters.

        The maximum number of filters in the chain has been limited to
        four, thus there can be at maximum of three non-last filters.
        Of these three non-last filters, only two are allowed to change
        the size of the data.
{{END}})FAF_CAL",
    R"FAF_CAL({{USR_O}}Read this technical reference excerpt from `lzma-file-format.txt`.{{USR_C}}{{AST_O}}2. References


0. Preface

        This document describes the .lzma file format, which is
        sometimes also called LZMA_Alone format. It is a legacy file
        format, which is being or has been replaced by the .xz format.
        The MIME type of the .lzma format is `application/x-lzma'.

        The most commonly used software to handle .lzma files are
        LZMA SDK, LZMA Utils, 7-Zip, and XZ Utils. This document
        describes some of the differences between these implementations
        and gives hints what subset of the .lzma format is the most
        portable.


0.1. Notices and Acknowledgements

        This file format was designed by Igor Pavlov for use in
        LZMA SDK. This document was written by Lasse Collin
        <lasse.collin@tukaani.org> using the documentation found
        from the LZMA SDK.

        This document has been put into the public domain.


0.2. Changes

        Last modified: 2024-04-08 17:35+0300

        From version 2011-04-12 11:55+0300 to 2022-07-13 21:00+0300:
        The section 1.1.3 was modified to allow End of Payload Marker
        with a known Uncompressed Size.


1. File Format

        +-+-+-+-+-+-+-+-+-+-+-+-+-+==========================+
        |         Header          |   LZMA Compressed Data   |
        +-+-+-+-+-+-+-+-+-+-+-+-+-+==========================+

        The .lzma format file consist of 13-byte Header followed by
        the LZMA Compressed Data.

        Unlike the .gz, .bz2, and .xz formats, it is not possible to
        concatenate multiple .lzma files as is and expect the
        decompression tool to decode the resulting file as if it were
        a single .lzma file.

        For example, the command line tools from LZMA Utils and
        LZMA SDK silently ignore all the data after the first .lzma
        stream. In contrast, the command line tool from XZ Utils
        considers the .lzma file to be corrupt if there is data after
        the first .lzma stream.


1.1. Header

        +------------+----+----+----+----+--+--+--+--+--+--+--+--+
        | Properties |  Dictionary Size  |   Uncompressed Size   |
        +------------+----+----+----+----+--+--+--+--+--+--+--+--+


1.1.1. Properties

        The Properties field contains three properties. An abbreviation
        is given in parentheses, followed by the value range of the
        property. The field consists of

            1) the number of literal context bits (lc, [0, 8]);
            2) the number of literal position bits (lp, [0, 4]); and
            3) the number of position bits (pb, [0, 4]).
{{END}})FAF_CAL",
    R"FAF_CAL({{USR_O}}Read this technical reference excerpt from `lzma-file-format.txt`.{{USR_C}}{{AST_O}}stream. In contrast, the command line tool from XZ Utils
        considers the .lzma file to be corrupt if there is data after
        the first .lzma stream.


1.1. Header

        +------------+----+----+----+----+--+--+--+--+--+--+--+--+
        | Properties |  Dictionary Size  |   Uncompressed Size   |
        +------------+----+----+----+----+--+--+--+--+--+--+--+--+


1.1.1. Properties

        The Properties field contains three properties. An abbreviation
        is given in parentheses, followed by the value range of the
        property. The field consists of

            1) the number of literal context bits (lc, [0, 8]);
            2) the number of literal position bits (lp, [0, 4]); and
            3) the number of position bits (pb, [0, 4]).

        The properties are encoded using the following formula:

            Properties = (pb * 5 + lp) * 9 + lc

        The following C code illustrates a straightforward way to
        decode the Properties field:

            uint8_t lc, lp, pb;
            uint8_t prop = get_lzma_properties();
            if (prop > (4 * 5 + 4) * 9 + 8)
                return LZMA_PROPERTIES_ERROR;

            pb = prop / (9 * 5);
            prop -= pb * 9 * 5;
            lp = prop / 9;
            lc = prop - lp * 9;

        XZ Utils has an additional requirement: lc + lp <= 4. Files
        which don't follow this requirement cannot be decompressed
        with XZ Utils. Usually this isn't a problem since the most
        common lc/lp/pb values are 3/0/2. It is the only lc/lp/pb
        combination that the files created by LZMA Utils can have,
        but LZMA Utils can decompress files with any lc/lp/pb.


1.1.2. Dictionary Size

        Dictionary Size is stored as an unsigned 32-bit little endian
        integer. Any 32-bit value is possible, but for maximum
        portability, only sizes of 2^n and 2^n + 2^(n-1) should be
        used.

        LZMA Utils creates only files with dictionary size 2^n,
        16 <= n <= 25. LZMA Utils can decompress files with any
        dictionary size.

        XZ Utils creates and decompresses .lzma files only with
        dictionary sizes 2^n and 2^n + 2^(n-1). If some other
        dictionary size is specified when compressing, the value
        stored in the Dictionary Size field is a rounded up, but the
        specified value is still used in the actual compression code.


1.1.3. Uncompressed Size

        Uncompressed Size is stored as unsigned 64-bit little endian
        integer. A special value of 0xFFFF_FFFF_FFFF_FFFF indicates{{END}})FAF_CAL",
    R"FAF_CAL({{USR_O}}Read this technical reference excerpt from `lzma-file-format.txt`.{{USR_C}}{{AST_O}}portability, only sizes of 2^n and 2^n + 2^(n-1) should be
        used.

        LZMA Utils creates only files with dictionary size 2^n,
        16 <= n <= 25. LZMA Utils can decompress files with any
        dictionary size.

        XZ Utils creates and decompresses .lzma files only with
        dictionary sizes 2^n and 2^n + 2^(n-1). If some other
        dictionary size is specified when compressing, the value
        stored in the Dictionary Size field is a rounded up, but the
        specified value is still used in the actual compression code.


1.1.3. Uncompressed Size

        Uncompressed Size is stored as unsigned 64-bit little endian
        integer. A special value of 0xFFFF_FFFF_FFFF_FFFF indicates
        that Uncompressed Size is unknown. End of Payload Marker (*)
        is used if Uncompressed Size is unknown. End of Payload Marker
        is allowed but rarely used if Uncompressed Size is known.
        XZ Utils 5.2.5 and older don't support .lzma files that have
        End of Payload Marker together with a known Uncompressed Size.

        XZ Utils rejects files whose Uncompressed Size field specifies
        a known size that is 256 GiB or more. This is to reject false
        positives when trying to guess if the input file is in the
        .lzma format. When Uncompressed Size is unknown, there is no
        limit for the uncompressed size of the file.

        (*) Some tools use the term End of Stream (EOS) marker
            instead of End of Payload Marker.


1.2. LZMA Compressed Data

        Detailed description of the format of this field is out of
        scope of this document.


2. References

        LZMA SDK - The original LZMA implementation
        https://7-zip.org/sdk.html

        7-Zip
        https://7-zip.org/

        LZMA Utils - LZMA adapted to POSIX-like systems
        https://tukaani.org/lzma/

        XZ Utils - The next generation of LZMA Utils
        https://tukaani.org/xz/

        The .xz file format - The successor of the .lzma format
        https://tukaani.org/xz/xz-file-format.txt{{END}})FAF_CAL",
    R"FAF_CAL({{USR_O}}Read this technical reference excerpt from `httplib.h`.{{USR_C}}{{AST_O}}/*
 * detail: type-erased storage used by UserData.
 * ABI-stable regardless of C++ standard — always uses this custom
 * implementation instead of std::any.
 */
namespace detail {

using any_type_id = const void *;

template <typename T> any_type_id any_typeid() noexcept {
  static const char id = 0;
  return &id;
}

struct any_storage {
  virtual ~any_storage() = default;
  virtual std::unique_ptr<any_storage> clone() const = 0;
  virtual any_type_id type_id() const noexcept = 0;
};

template <typename T> struct any_value final : any_storage {
  T value;
  template <typename U> explicit any_value(U &&v) : value(std::forward<U>(v)) {}
  std::unique_ptr<any_storage> clone() const override {
    return std::unique_ptr<any_storage>(new any_value<T>(value));
  }
  any_type_id type_id() const noexcept override { return any_typeid<T>(); }
};

} // namespace detail

class UserData {
public:
  UserData() = default;
  UserData(UserData &&) noexcept = default;
  UserData &operator=(UserData &&) noexcept = default;

  UserData(const UserData &o) {
    for (const auto &e : o.entries_) {
      if (e.second) { entries_[e.first] = e.second->clone(); }
    }
  }

  UserData &operator=(const UserData &o) {
    if (this != &o) {
      entries_.clear();
      for (const auto &e : o.entries_) {
        if (e.second) { entries_[e.first] = e.second->clone(); }
      }
    }
    return *this;
  }

  template <typename T> void set(const std::string &key, T &&value) {
    using D = typename std::decay<T>::type;
    entries_[key].reset(new detail::any_value<D>(std::forward<T>(value)));
  }

  template <typename T> T *get(const std::string &key) noexcept {
    auto it = entries_.find(key);
    if (it == entries_.end() || !it->second) { return nullptr; }
    if (it->second->type_id() != detail::any_typeid<T>()) { return nullptr; }
    return &static_cast<detail::any_value<T> *>(it->second.get())->value;
  }

  template <typename T> const T *get(const std::string &key) const noexcept {
    auto it = entries_.find(key);
    if (it == entries_.end() || !it->second) { return nullptr; }
    if (it->second->type_id() != detail::any_typeid<T>()) { return nullptr; }
    return &static_cast<const detail::any_value<T> *>(it->second.get())->value;
  }

  bool has(const std::string &key) const noexcept {
    return entries_.find(key) != entries_.end();
  }

  void erase(const std::string &key) { entries_.erase(key); }

  void clear() noexcept { entries_.clear(); }

private:
  std::unordered_map<std::string, std::unique_ptr<detail::any_storage>>
      entries_;
};

struct Response;{{END}})FAF_CAL",
    R"FAF_CAL({{USR_O}}Read this technical reference excerpt from `httplib.h`.{{USR_C}}{{AST_O}}size_t id) {
  if (is_prohibited_header_name(key)) {
#ifndef CPPHTTPLIB_NO_EXCEPTIONS
    std::string msg = "Prohibited header name '" + key + "' is specified.";
    throw std::invalid_argument(msg);
#else
    return "";
#endif
  }

  auto rng = headers.equal_range(key);
  auto it = bounded_next(rng.first, id, rng.second);
  if (it != rng.second) { return it->second.c_str(); }
  return def;
}

inline size_t get_header_value_count(const Headers &headers,
                                     const std::string &key) {
  return headers.count(key);
}

// RFC 9110 Section 5.2 and 5.3: a field that is defined as a comma-separated
// list may be sent as several field lines, and the combined field value is
// those values joined by commas in the order they were received. Callers that
// parse such a list must work on the combined value; reading only the first
// occurrence silently drops whatever the later field lines carry.
inline std::string get_combined_header_value(const Headers &headers,
                                             const std::string &key) {
  std::string combined;
  auto rng = headers.equal_range(key);
  for (auto it = rng.first; it != rng.second; ++it) {
    // RFC 9110 Section 5.6.1.2: a recipient has to parse and ignore empty list
    // elements, so an empty field line must not contribute a bare comma to the
    // combined value.
    if (it->second.empty()) { continue; }
    if (!combined.empty()) { combined += ", "; }
    combined += it->second;
  }
  return combined;
}

inline bool has_header_token(const Headers &headers, const std::string &key,
                             const std::string &token) {
  // RFC 9110 7.6.1: a comma-separated token list field such as Connection may
  // carry several tokens, and RFC 9110 5.3 lets that list be split across
  // several lines. Match complete tokens rather than searching the raw value,
  // so that a value such as "notupgrade" is not read as the token "upgrade".
  auto rng = headers.equal_range(key);
  for (auto it = rng.first; it != rng.second; ++it) {
    const auto &value = it->second;
    if (split_find(value.data(), value.data() + value.size(), ',',
                   [&](const char *b, const char *e) {
                     return case_ignore::equal(std::string(b, e), token);
                   })) {
      return true;
    }
  }
  return false;
}

template <typename Map>
inline typename Map::mapped_type
get_multimap_value(const Map &m, const std::string &key, size_t id) {
  auto rng = m.equal_range(key);
  auto it = bounded_next(rng.first, id, rng.second);{{END}})FAF_CAL",
    R"FAF_CAL({{USR_O}}Read this technical reference excerpt from `httplib.h`.{{USR_C}}{{AST_O}}*/
// HTTP client implementation
inline ClientImpl::ClientImpl(const std::string &host)
    : ClientImpl(host, 80, std::string(), std::string()) {}

inline ClientImpl::ClientImpl(const std::string &host, int port)
    : ClientImpl(host, port, std::string(), std::string()) {}

inline ClientImpl::ClientImpl(const std::string &host, int port,
                              const std::string &client_cert_path,
                              const std::string &client_key_path)
    : host_(detail::escape_abstract_namespace_unix_domain(host)), port_(port),
      client_cert_path_(client_cert_path), client_key_path_(client_key_path) {}

inline ClientImpl::~ClientImpl() {
  // Wait until all the requests in flight are handled.
  size_t retry_count = 10;
  while (retry_count-- > 0) {
    {
      std::lock_guard<std::mutex> guard(socket_mutex_);
      if (socket_requests_in_flight_ == 0) { break; }
    }
    std::this_thread::sleep_for(std::chrono::milliseconds{1});
  }

  std::lock_guard<std::mutex> guard(socket_mutex_);
  shutdown_socket(socket_);
  close_socket(socket_);
}

inline bool ClientImpl::is_valid() const { return true; }

inline bool
ClientImpl::is_proxy_enabled_for_host(const std::string &host) const {
  if (proxy_host_.empty() || proxy_port_ == -1) { return false; }
  if (no_proxy_entries_.empty()) { return true; }
  // host_ is const so its normalized form is invariant; cache it. The
  // cross-host path (setup_redirect_client passing next_host) re-normalizes.
  if (host == host_) {
    if (!host_normalized_valid_) {
      host_normalized_ = detail::normalize_target(host_);
      host_normalized_valid_ = true;
    }
    return !detail::host_matches_no_proxy(host_normalized_, no_proxy_entries_);
  }
  auto target = detail::normalize_target(host);
  return !detail::host_matches_no_proxy(target, no_proxy_entries_);
}

inline socket_t ClientImpl::create_client_socket(Error &error) const {
  if (is_proxy_enabled_for_host(host_)) {
    return detail::create_client_socket(
        proxy_host_, std::string(), proxy_port_, address_family_, tcp_nodelay_,
        ipv6_v6only_, socket_options_, connection_timeout_sec_,
        connection_timeout_usec_, read_timeout_sec_, read_timeout_usec_,
        write_timeout_sec_, write_timeout_usec_, interface_, error,
        stop_interrupt());
  }

  // Check is custom IP or hostname specified for host_
  std::string connect_host;
  std::string ip;
  detail::apply_addr_map(addr_map_, host_, connect_host, ip);

  return detail::create_client_socket({{END}})FAF_CAL",
    R"FAF_CAL({{USR_O}}Read this technical reference excerpt from `DEPLOYMENT.md`.{{USR_C}}{{AST_O}}- **`faf-webui`** (group `faf`) — runs `faf-webui`, reads model directories, writes profiles under `/var/lib/faf/profiles`, and talks to the supervisor over `/run/faf/control.sock`.

## 1. Quick setup (systemd / package installs)

Use the bundled `faf-allow` helper to grant least-privilege ACLs (traverse-only `+x` on parents, `rX` on models, `rwX` on `prompt-cache`) and auto-configure `ProtectHome=read-only` + `ReadWritePaths` drop-ins when paths live under `/home/...`:

```bash
sudo faf-allow /path/to/models --cache-dir /path/to/models/prompt-cache
# or without a disk prompt-cache:
sudo faf-allow /path/to/models --no-cache
```

`daemon-reload` and `try-restart` only run when drop-in contents actually change.

## 2. Manual read-only model directories

Model weight directories only need read access for both services:

```bash
sudo chmod -R a+rX /models
```

Or without changing ownership, using POSIX ACLs:

```bash
sudo setfacl -R -m u:faf:rX,u:faf-webui:rX /path/to/models
```

Small per-model sidecar caches (`draft2s_pca_r1024.bin` / `<weights>.pca_r1024.bin`, ~6 MiB, and `mtp_calib_cache.json`) are read from next to `weights.faf` if present. When the weights directory is read-only, `faf-server` automatically stores and reloads them in `$CACHE_DIRECTORY` (`/var/cache/faf` via `CacheDirectory=faf`, or `$XDG_CACHE_HOME/faf`) keyed by the weights path hash — so `.faf` directories can stay strictly read-only.

## 3. Disk `prompt-cache` options

Because `prompt-cache` can reach tens of GiB (default `prompt-cache-gib = 128`), it is **not** moved into `/var/lib/faf` (which may sit on a small system SSD). `faf-server.service` uses `ProtectSystem=full`, so standard `chown`/`setfacl` works on `/models` and `/mnt/...` without extra `ReadWritePaths=`. Pick one of:

1. **Same NVMe as models (default `<models_dir>/prompt-cache`):**
   ```bash
   sudo mkdir -p /models/prompt-cache
   sudo chown faf:faf /models/prompt-cache
   # or with ACLs:
   # sudo setfacl -R -m u:faf:rwX /models/prompt-cache
   # sudo setfacl -d -m u:faf:rwX /models/prompt-cache
   ```
2. **Separate dedicated NVMe (e.g. `/mnt/cache/faf`):**
   ```bash
   sudo mkdir -p /mnt/cache/faf
   sudo chown faf:faf /mnt/cache/faf
   ```
   and set in your profile config:
   ```ini
   prompt-cache-dir = /mnt/cache/faf
   ```
3. **No disk writes:**
   ```ini
   prompt-cache = ram   # or off
   ```

## 4. Models stored under `/home/<user>`
{{END}})FAF_CAL",
    R"FAF_CAL({{USR_O}}Read this technical reference excerpt from `DEPLOYMENT.md`.{{USR_C}}{{AST_O}}## 3. Disk `prompt-cache` options

Because `prompt-cache` can reach tens of GiB (default `prompt-cache-gib = 128`), it is **not** moved into `/var/lib/faf` (which may sit on a small system SSD). `faf-server.service` uses `ProtectSystem=full`, so standard `chown`/`setfacl` works on `/models` and `/mnt/...` without extra `ReadWritePaths=`. Pick one of:

1. **Same NVMe as models (default `<models_dir>/prompt-cache`):**
   ```bash
   sudo mkdir -p /models/prompt-cache
   sudo chown faf:faf /models/prompt-cache
   # or with ACLs:
   # sudo setfacl -R -m u:faf:rwX /models/prompt-cache
   # sudo setfacl -d -m u:faf:rwX /models/prompt-cache
   ```
2. **Separate dedicated NVMe (e.g. `/mnt/cache/faf`):**
   ```bash
   sudo mkdir -p /mnt/cache/faf
   sudo chown faf:faf /mnt/cache/faf
   ```
   and set in your profile config:
   ```ini
   prompt-cache-dir = /mnt/cache/faf
   ```
3. **No disk writes:**
   ```ini
   prompt-cache = ram   # or off
   ```

## 4. Models stored under `/home/<user>`

`faf-webui.service` enables `ProtectHome=yes`. If your models live inside `/home/<user>`, add a drop-in override with `ProtectHome=read-only` to **both** services (`faf-server.service` and `faf-webui.service`) and grant traverse (`+x`) on the home directory:

```bash
sudo systemctl edit faf-server.service faf-webui.service
```

```ini
[Service]
ProtectHome=read-only
```

```bash
sudo setfacl -m u:faf:x,u:faf-webui:x /home/<user>
sudo systemctl daemon-reload
sudo systemctl restart faf-server.service faf-webui.service
```

## 5. Podman / Compose (`compose.yaml`)

Point `FAF_MODELS_DIR` at your whole top-level models directory — you do not need to isolate `.faf` models into a separate folder or mount each model individually:

```bash
FAF_MODELS_DIR=/path/to/your/models podman compose up -d
```

The WebUI scanner ignores non-`.faf` files (including `.gguf`, safetensors, etc.) and only reads the small `.faf` header metadata block, so mounting a mixed directory adds no disk scan overhead. On SELinux hosts (Fedora/RHEL), append `:Z` to the bind mounts in `compose.yaml` if needed.{{END}})FAF_CAL",
    R"FAF_CAL({{USR_O}}Read this technical reference excerpt from `DEPLOYMENT.md`.{{USR_C}}{{AST_O}}```
   and set in your profile config:
   ```ini
   prompt-cache-dir = /mnt/cache/faf
   ```
3. **No disk writes:**
   ```ini
   prompt-cache = ram   # or off
   ```

## 4. Models stored under `/home/<user>`

`faf-webui.service` enables `ProtectHome=yes`. If your models live inside `/home/<user>`, add a drop-in override with `ProtectHome=read-only` to **both** services (`faf-server.service` and `faf-webui.service`) and grant traverse (`+x`) on the home directory:

```bash
sudo systemctl edit faf-server.service faf-webui.service
```

```ini
[Service]
ProtectHome=read-only
```

```bash
sudo setfacl -m u:faf:x,u:faf-webui:x /home/<user>
sudo systemctl daemon-reload
sudo systemctl restart faf-server.service faf-webui.service
```

## 5. Podman / Compose (`compose.yaml`)

Point `FAF_MODELS_DIR` at your whole top-level models directory — you do not need to isolate `.faf` models into a separate folder or mount each model individually:

```bash
FAF_MODELS_DIR=/path/to/your/models podman compose up -d
```

The WebUI scanner ignores non-`.faf` files (including `.gguf`, safetensors, etc.) and only reads the small `.faf` header metadata block, so mounting a mixed directory adds no disk scan overhead. On SELinux hosts (Fedora/RHEL), append `:Z` to the bind mounts in `compose.yaml` if needed.{{END}})FAF_CAL",
    R"FAF_CAL({{USR_O}}Read this technical reference excerpt from `BENCHMARKS.md`.{{USR_C}}{{AST_O}}### 2.1 MTP Vocabulary Filter: Universal `all` vs Localized `en+ru` (Historical 1.0.0 Ablation on 125B)

The engine provides `--mtp-vocab-filter` to control the vocabulary coverage of the MTP draft head without affecting the full base model vocabulary (`--lm-head-2stage` / full Q8 verifier always evaluates the full 248,320-token vocabulary, preserving 100.000% Bit-Identity `H_all == H_en_ru`). On `1.0.0` (legacy Q4 draft head on 125B), pruning from `all` (248,320 rows, 357.6 MB) to `en+ru` (160,904 rows, 231.7 MB) cut draft latency from 2.11 ms to 1.57 ms (**+4.4% to +4.6%** decode throughput). With `--draft-head-2stage on` (default since `1.5.0`), the candidate shortlist already cuts draft latency further, while `en+ru` remains recommended for English/Russian production deployments.

---

## 3. Agentic Tool-Call Suite (`E1–E11`, `suffix-draft = off` vs `on`, `1.8.0`)

- **Execution Profile:** 1 Active Slot, `T = 0.0`, `n = 5` trials per case (`prompt-cache = off`, `suffix-draft-max = 10`, `suffix-min-match = 4`).
- **Script:** [`tools/bench_agentic_tools.py`](../tools/bench_agentic_tools.py) (`--suite B --trials 5`), covering `edit`, `edit_batch`, `apply_patch`, parallel `grep_search`/`read_file`/`bash`, full-file refactor (`E5`), and tool abstention (`E11`).
- **Determinism:** All 11 cases are **100.000% deterministic** across all 5 trials in both `suffix-draft = off` and `suffix-draft = on`.

| Case | Workflow | Qwen4-35B-A3B (`off` → `on`, Δ) | Qwen 3.8 Flash Next (`off` → `on`, Δ) |
|---|---|---|---|
| **E1** | `edit` (`kernels/hc.hip` check + comment) | 136.83 ± 0.13 → **150.45 ± 0.03** (**+9.95%**) | 125.01 ± 0.12 → 124.80 ± 0.14 (-0.16%) |
| **E2** | `edit` (multi-file `SuffixIndex` + config) | 209.64 ± 0.18 → 189.85 ± 0.11 (-9.44%) | 124.36 ± 0.10 → **141.22 ± 0.13** (**+13.56%**) |
| **E3** | `edit` (clang `-Wshorten-64-to-32` fix) | 143.38 ± 0.35 → **169.37 ± 0.04** (**+18.12%**) | 137.01 ± 0.06 → 127.02 ± 0.17 (-7.29%) |
| **E4** | `edit` (add 2 unit tests in `main()`) | 157.80 ± 0.28 → 153.78 ± 0.06 (-2.55%) | 147.31 ± 0.09 → **188.68 ± 0.59** (**+28.08%**) |
| **E5** | Full-file refactor (`suffix_draft.hpp`, no tools) | 185.45 ± 0.38 → **237.60 ± 0.09** (**+28.12%**) | 121.57 ± 0.13 → **147.56 ± 0.03** (**+21.38%**) |
| **E6** | `edit_batch` (3 batched replacements) | 185.57 ± 0.55 → **199.61 ± 0.53** (+7.57%) | 126.45 ± 0.24 → **129.50 ± 0.23** (+2.41%) |{{END}})FAF_CAL",
    R"FAF_CAL({{USR_O}}请阅读并简要总结下面这段技术与开发文档。{{USR_C}}{{AST_O}}好的，以下是文档的核心内容：
FastAPI 有一个官方 VS Code 扩展（以及 Cursor），它提供了很多功能，包括路径操作浏览器、路径操作搜索、测试中的 CodeLens 导航（从测试跳转到定义），以及 FastAPI Cloud 部署和日志，全部都可以在你的编辑器中完成。
该行显示了你的应用在本机所提供服务的 URL 地址。
交互式 API 文档
你将会看到自动生成的交互式 API 文档（由 Swagger UI 提供）：
可选的 API 文档
你将会看到可选的自动生成文档 （由 ReDoc 提供）：
FastAPI 使用定义 API 的 OpenAPI 标准将你的所有 API 转换成「模式」。
「模式」是对事物的一种定义或描述。它并非具体的实现代码，而只是抽象的描述。
在这种场景下，OpenAPI 是一种规定如何定义 API 模式的规范。
「模式」的定义包括你的 API 路径，以及它们可能使用的参数等等。
「模式」这个术语也可能指的是某些数据比如 JSON 的结构。
在这种情况下，它可以表示 JSON 的属性及其具有的数据类型，等等。
OpenAPI 和 JSON Schema
OpenAPI 为你的 API 定义 API 模式。该模式中包含了你的 API 发送和接收的数据的定义（或称为「模式」），这些定义通过 JSON 数据模式标准 JSON Schema 所生成。
查看 openapi.json
如果你对原始的 OpenAPI 模式长什么样子感到好奇，FastAPI 自动生成了包含所有 API 描述的 JSON（模式）。
OpenAPI 的用途
驱动 FastAPI 内置的 2 个交互式文档系统的正是 OpenAPI 模式。
并且还有数十种替代方案，它们全部都基于 OpenAPI。你可以轻松地将这些替代方案中的任何一种添加到使用 FastAPI 构建的应用程序中。
你还可以使用它自动生成与你的 API 进行通信的客户端代码。例如 web 前端，移动端或物联网嵌入程序。
在 pyproject.toml 中配置应用 entrypoint
你可以在 pyproject.toml 文件中配置应用的位置，例如：
该 entrypoint 会告诉 fastapi 命令按如下方式导入应用：
带路径或使用 --entrypoint CLI 选项的 fastapi dev
你也可以把文件路径传给 fastapi dev 命令，它会尝试推断要使用的 FastAPI 应用对象：
或者，你也可以给 fastapi dev 命令传入 --entrypoint 选项：
但这样每次调用 fastapi 命令时都需要记得传入正确的路径\entrypoint。
另外，其他工具可能无法找到它，例如 VS Code 扩展 或 FastAPI Cloud，因此推荐在 pyproject.toml 中使用 entrypoint 。
部署你的应用（可选）{{END}})FAF_CAL",
    R"FAF_CAL({{USR_O}}请阅读并简要总结下面这段技术与开发文档。{{USR_C}}{{AST_O}}好的，以下是文档的核心内容：
你可以选择用一条命令将 FastAPI 应用部署到 FastAPI Cloud。🚀
CLI 会自动检测你的 FastAPI 应用并将其部署到云端。如果你尚未登录，浏览器会打开以完成认证流程。
就这些！现在你可以通过该 URL 访问你的应用了。✨
分步概括
步骤 1：导入 FastAPI
FastAPI 是一个为你的 API 提供了所有功能的 Python 类。
FastAPI 是直接从 Starlette 继承的类。
你也可以通过 FastAPI 使用所有的 Starlette 的功能。
步骤 2：创建一个 FastAPI 「实例」
这里的变量 app 会是 FastAPI 类的一个「实例」。
这个实例将是创建你所有 API 的主要交互对象。
步骤 3：创建一个 路径操作
这里的「路径」指的是 URL 中从第一个 / 起的后半部分。
开发 API 时，「路径」是用来分离「关注点」和「资源」的主要手段。
在 HTTP 协议中，你可以使用以上的其中一种（或多种）「方法」与每个路径进行通信。
在开发 API 时，你通常使用特定的 HTTP 方法去执行特定的行为。
因此，在 OpenAPI 中，每一个 HTTP 方法都被称为「操作」。
定义一个 路径操作装饰器
@app.get("/") 告诉 FastAPI 在它下方的函数负责处理如下访问请求：
@something 语法在 Python 中被称为「装饰器」。
像一顶漂亮的装饰帽一样，将它放在一个函数的上方（我猜测这个术语的命名就是这么来的）。
装饰器接收位于其下方的函数并且用它完成一些工作。
在我们的例子中，这个装饰器告诉 FastAPI 位于其下方的函数对应着 路径 / 加上 get 操作 。
FastAPI 没有强制要求操作有任何特定的含义。
比如，当使用 GraphQL 时通常你所有的动作都通过 POST 一种方法执行。
步骤 4：定义 路径操作函数
函数 ：是位于「装饰器」下方的函数（位于 @app.get("/") 下方）。
每当 FastAPI 接收一个使用 GET 方法访问 URL「 / 」的请求时这个函数会被调用。
你也可以将其定义为常规函数而不使用 async def :
如果你不知道两者的区别，请查阅 并发: 赶时间吗？ 。
步骤 5：返回内容
你可以返回一个 dict 、 list ，像 str 、 int 一样的单个值，等等。
你还可以返回 Pydantic 模型（稍后你将了解更多）。
还有许多其他将会自动转换为 JSON 的对象和模型（包括 ORM 对象等）。尝试下使用你最喜欢的一种，它很有可能已经被支持。
步骤 6：部署{{END}})FAF_CAL",
    R"FAF_CAL({{USR_O}}请阅读并简要总结下面这段技术与开发文档。{{USR_C}}{{AST_O}}好的，以下是文档的核心内容：
用一条命令将你的应用部署到 FastAPI Cloud ： fastapi deploy 。🎉
关于 FastAPI Cloud
FastAPI Cloud 由 FastAPI 的作者和团队打造。
它以最小的投入简化了 构建 、 部署 和 访问 API 的流程。
它把使用 FastAPI 构建应用的相同 开发者体验 带到了将应用 部署 到云端的过程。🎉
FastAPI Cloud 是 FastAPI 及其朋友们 开源项目的主要赞助和资金提供方。✨
部署到其他云服务商
FastAPI 是开源并基于标准的。你可以将 FastAPI 应用部署到你选择的任何云服务商。
按照你的云服务商的指南部署 FastAPI 应用即可。🤓
编写一个 路径操作装饰器 ，如 @app.get("/") 。
定义一个 路径操作函数 ，如 def root(): ... 。
使用命令 fastapi dev 运行开发服务器。
可选：使用 fastapi deploy 部署你的应用。
安全 - 第一步
而 前端 在另一个域名，或同一域名的不同路径（或在移动应用中）。
你希望前端能通过 username 和 password 与后端进行身份验证。
我们可以用 OAuth2 在 FastAPI 中实现它。
但为了节省你的时间，不必为获取少量信息而通读冗长的规范。
先直接运行代码看看效果，之后再回过头理解其背后的原理。
创建 main.py
当你运行 uv add "fastapi[standard]" 命令时， python-multipart 包会随 FastAPI 自动安装。
但是，如果你使用 uv add fastapi 命令，默认不会包含 python-multipart 包。
这是因为 OAuth2 使用“表单数据”来发送 username 和 password 。
页面右上角已经有一个崭新的“Authorize”按钮。
你的 路径操作 右上角还有一个可点击的小锁图标。
点击它，会弹出一个授权表单，可输入 username 和 password （以及其它可选字段）：
目前无论在表单中输入什么都不会生效，我们稍后就会实现它。
这当然不是面向最终用户的前端，但它是一个很棒的自动化工具，可交互式地为整个 API 提供文档。
password 流
password “流”（flow）是 OAuth2 定义的处理安全与身份验证的一种方式。
OAuth2 的设计目标是让后端或 API 与负责用户认证的服务器解耦。
但在这个例子中， FastAPI 应用同时处理 API 和认证。
用户在前端输入 username 和 password ，然后按下 Enter 。
前端（运行在用户浏览器中）把 username 和 password 发送到我们 API 中的特定 URL（使用 tokenUrl="token" 声明）。
API 校验 username 和 password ，并返回一个“令牌”（这些我们尚未实现）。{{END}})FAF_CAL",
    R"FAF_CAL({{USR_O}}请阅读并简要总结下面这段技术与开发文档。{{USR_C}}{{AST_O}}好的，以下是文档的核心内容：
“令牌”只是一个字符串，包含一些内容，之后可用来验证该用户。
如果令牌被窃取，风险也更小。它不像一把永久有效的钥匙（在大多数情况下）。
因此，为了与我们的 API 进行身份验证，它会发送一个 Authorization 请求头，值为 Bearer 加上令牌。
如果令牌内容是 foobar ， Authorization 请求头的内容就是： Bearer foobar 。
FastAPI 的 OAuth2PasswordBearer
FastAPI 在不同抽象层级提供了多种安全工具。
本示例将使用 OAuth2 的 Password 流程并配合 Bearer 令牌，通过 OAuth2PasswordBearer 类来实现。
对于大多数用例，它也可能是最佳选择，除非你是 OAuth2 专家，并明确知道为何其他方案更适合你的需求。
在那种情况下， FastAPI 同样提供了相应的构建工具。
创建 OAuth2PasswordBearer 类实例时，需要传入 tokenUrl 参数。该参数包含客户端（运行在用户浏览器中的前端）用来发送 username 和 password 以获取令牌的 URL。
这里的 tokenUrl="token" 指向的是尚未创建的相对 URL token ，等价于 ./token 。
使用相对 URL 很重要，这能确保你的应用在诸如使用代理等高级用例中依然正常工作。
这个参数不会创建该端点 / 路径操作 ，而是声明客户端应使用 /token 这个 URL 来获取令牌。这些信息会用于 OpenAPI，进而用于交互式 API 文档系统。
如果你是非常严格的 “Pythonista”，可能不喜欢使用参数名 tokenUrl 而不是 token url 。
这是因为它使用了与 OpenAPI 规范中相同的名称。这样当你需要深入了解这些安全方案时，可以直接复制粘贴去查找更多信息。
oauth2 scheme 变量是 OAuth2PasswordBearer 的一个实例，同时它也是“可调用”的。
现在你可以通过 Depends 将 oauth2 scheme 作为依赖传入。
该依赖会提供一个 str ，赋值给 路径操作函数 的参数 token 。
FastAPI 会据此在 OpenAPI 架构（以及自动生成的 API 文档）中定义一个“安全方案”。
FastAPI 之所以知道可以使用（在依赖中声明的） OAuth2PasswordBearer 在 OpenAPI 中定义安全方案，是因为它继承自 fastapi.security.oauth2.OAuth2 ，而后者又继承自 fastapi.security.base.SecurityBase 。
所有与 OpenAPI（以及自动 API 文档）集成的安全工具都继承自 SecurityBase ，这就是 FastAPI 能将它们集成到 OpenAPI 的方式。{{END}})FAF_CAL",
    R"FAF_CAL({{USR_O}}请阅读并简要总结下面这段技术与开发文档。{{USR_C}}{{AST_O}}好的，以下是文档的核心内容：
它会在请求中查找 Authorization 请求头，检查其值是否为 Bearer 加上一些令牌，并将该令牌作为 str 返回。
如果没有 Authorization 请求头，或者其值不包含 Bearer 令牌，它会直接返回 401 状态码错误（ UNAUTHORIZED ）。
你甚至无需检查令牌是否存在即可返回错误；只要你的函数被执行，就可以确定会拿到一个 str 类型的令牌。
我们还没有验证令牌是否有效，但这已经是一个良好的开端。
只需增加三四行代码，你就已经拥有了一种初步的安全机制。
SQL（关系型）数据库
FastAPI 并不要求你使用 SQL（关系型）数据库。你可以使用你想用的 任何数据库 。
这里，我们来看一个使用 SQLModel 的示例。
SQLModel 基于 SQLAlchemy 和 Pydantic 构建。它由 FastAPI 的同一作者制作，旨在完美匹配需要使用 SQL 数据库 的 FastAPI 应用程序。
你可以使用任意其他你想要的 SQL 或 NoSQL 数据库类库（在某些情况下称为 "ORMs" ），FastAPI 不会强迫你使用任何东西。😎
由于 SQLModel 基于 SQLAlchemy，因此你可以轻松使用任何由 SQLAlchemy 支持的数据库 （这也让它们被 SQLModel 支持），例如：
在这个示例中，我们将使用 SQLite ，因为它使用单个文件，并且 Python 对其有集成支持。因此，你可以直接复制这个示例并运行。
之后，对于你的生产应用程序，你可能会想要使用像 PostgreSQL 这样的数据库服务器。
这是一个非常简单和简短的教程。如果你想了解一般的数据库、SQL 或更高级的功能，请查看 SQLModel 文档。
安装 SQLModel
创建含有单一模型的应用
我们先创建应用的最简单的第一个版本，只有一个 SQLModel 模型。
稍后我们将通过下面的 多个模型 提高其安全性和多功能性。🤓
Hero 类与 Pydantic 模型非常相似（实际上，从底层来看，它 确实就是一个 Pydantic 模型 ）。
table=True 会告诉 SQLModel 这是一个 表模型 ，它应该表示 SQL 数据库中的一个 表 ，而不仅仅是一个 数据模型 （就像其他常规的 Pydantic 类一样）。
Field(primary key=True) 会告诉 SQLModel id 是 SQL 数据库中的 主键 （你可以在 SQLModel 文档中了解更多关于 SQL 主键的信息）。{{END}})FAF_CAL",
    R"FAF_CAL({{USR_O}}以下の技術ドキュメントを読み、要点を簡潔にまとめてください。{{USR_C}}{{AST_O}}承知しました。主な内容は次の通りです。
最もシンプルなFastAPIファイルは以下のようになります:
FastAPIにはVS Code向けの公式拡張機能（およびCursor）があります。path operation explorer、path operation search、テスト内のCodeLensナビゲーション（テストから定義へジャンプ）、FastAPI Cloudへのデプロイとログなど、多くの機能をすべてエディタから利用できます。
この行はローカルマシンでアプリが提供されているURLを示しています。
対話的APIドキュメント
自動生成された対話的APIドキュメントが表示されます（Swagger UIで提供）:
代替APIドキュメント
代替の自動生成ドキュメントが表示されます（ReDocによって提供）:
FastAPI は、APIを定義するための OpenAPI 標準規格を使用して、すべてのAPIの「スキーマ」を生成します。
「スキーマ」は定義または説明です。実装コードではなく、単なる抽象的な説明です。
API「スキーマ」
ここでは、OpenAPIはAPIのスキーマ定義の方法を規定する仕様です。
このスキーマ定義はAPIパス、受け取り可能なパラメータなどが含まれます。
データ「スキーマ」
「スキーマ」という用語は、JSONコンテンツなどの一部のデータの形状を指す場合もあります。
そのような場合、スキーマはJSON属性とそれらが持つデータ型などを意味します。
OpenAPIおよびJSONスキーマ
OpenAPIはAPIのためのAPIスキーマを定義します。そして、そのスキーマには、JSONデータスキーマの標準である JSON Schema を使用して、APIによって送受信されるデータの定義（または「スキーマ」）が含まれます。
openapi.json を確認
素のOpenAPIスキーマがどのようなものか興味がある場合、FastAPIはすべてのAPIの説明を含むJSON（スキーマ）を自動的に生成します。
OpenAPIの目的
OpenAPIスキーマは、FastAPIに含まれている2つのインタラクティブなドキュメントシステムの動力源です。
そして、OpenAPIに基づいた代替案が数十通りあります。 FastAPI で構築されたアプリケーションに、これらの選択肢を簡単に追加できます。
また、APIと通信するクライアント用のコードを自動的に生成するために使用することもできます。たとえば、フロントエンド、モバイル、またはIoTアプリケーションです。{{END}})FAF_CAL",
    R"FAF_CAL({{USR_O}}以下の技術ドキュメントを読み、要点を簡潔にまとめてください。{{USR_C}}{{AST_O}}承知しました。主な内容は次の通りです。
pyproject.toml でアプリの entrypoint を設定
pyproject.toml でアプリの場所を次のように設定できます:
この entrypoint は、 fastapi コマンドに対して、次のようにアプリをインポートすべきであることを伝えます:
このときは entrypoint を次のように設定します:
パス指定の fastapi dev または --entrypoint CLIオプション
fastapi dev コマンドにファイルパスを渡すこともでき、使用すべきFastAPIのappオブジェクトを推測します:
または、 fastapi dev コマンドに --entrypoint オプションを渡すこともできます:
ただし、その場合は毎回 fastapi コマンドを呼ぶたびに正しいパスや entrypoint を渡すことを覚えておく必要があります。
さらに、他のツール（たとえば、VS Code 拡張機能やFastAPI Cloud）が見つけられない場合があります。そのため、 pyproject.toml の entrypoint を使うことを推奨します。
アプリをデプロイ（任意）
任意でFastAPIアプリをFastAPI Cloudに1コマンドでデプロイできます。 🚀
CLIはFastAPIアプリケーションを自動検出してクラウドにデプロイします。ログインしていない場合、認証を完了するためにブラウザが開きます。
以上です！これで、そのURLでアプリにアクセスできます。 ✨
ステップ毎の要約
Step 1: FastAPI をインポート
FastAPI は、APIのすべての機能を提供するPythonクラスです。
FastAPI は Starlette を直接継承するクラスです。
FastAPI でもStarletteのすべての機能を利用可能です。
Step 2: FastAPI の「インスタンス」を生成
ここで、 app 変数が FastAPI クラスの「インスタンス」になります。
これが、すべてのAPIを作成するための主要なポイントになります。
Step 3: path operation を作成
ここでの「パス」とは、最初の / から始まるURLの最後の部分を指します。
「パス」は一般に「エンドポイント」または「ルート」とも呼ばれます。
APIを構築する際、「パス」は「関心事」と「リソース」を分離するための主要な方法です。
ここでの「オペレーション」とは、HTTPの「メソッド」の1つを指します。
HTTPプロトコルでは、これらの「メソッド」の1つ（または複数）を使用して各パスにアクセスできます。{{END}})FAF_CAL",
    R"FAF_CAL({{USR_O}}以下の技術ドキュメントを読み、要点を簡潔にまとめてください。{{USR_C}}{{AST_O}}承知しました。主な内容は次の通りです。
APIを構築するときは、通常、これらの特定のHTTPメソッドを使用して特定のアクションを実行します。
したがって、OpenAPIでは、各HTTPメソッドは「オペレーション」と呼ばれます。
path operation デコレータ を定義
@app.get("/") は直下の関数が下記のリクエストの処理を担当することを FastAPI に伝えます:
Pythonにおける @something シンタックスはデコレータと呼ばれます。
「デコレータ」は関数の上に置きます。かわいらしい装飾的な帽子のようです（この用語の由来はそこにあると思います）。
「デコレータ」は直下の関数を受け取り、それを使って何かを行います。
私たちの場合、このデコレーターは直下の関数が オペレーション get を使用した パス / に対応することを FastAPI に通知します。
これが「 path operation デコレータ 」です。
各オペレーション (HTTPメソッド)は自由に使用できます。
FastAPI は特定の意味づけを強制しません。
ここでの情報は、要件ではなくガイドラインとして提示されます。
例えば、GraphQLを使用する場合、通常は POST オペレーションのみを使用してすべてのアクションを実行します。
Step 4: path operation 関数 を定義
以下は「 path operation 関数 」です:
関数 : 「デコレータ」の直下にある関数 ( @app.get("/") の直下) です。
この関数は、 GET オペレーションを使ったURL「 / 」へのリクエストを受け取るたびに FastAPI によって呼び出されます。
async def の代わりに通常の関数として定義することもできます:
違いが分からない場合は、Async: 「急いでいますか？」 を確認してください。
Step 5: コンテンツの返信
dict 、 list 、 str 、 int などの単一の値を返すことができます。
Pydanticモデルを返すこともできます（後で詳しく説明します）。
JSONに自動的に変換
セキュリティ - 最初の一歩
あるドメインに、 バックエンド APIを持っているとしましょう。
そして、別のドメインか同じドメインの違うパス（またはモバイルアプリケーションの中）に フロントエンド を持っています。
さらに、フロントエンドが ユーザー名 と パスワード を使って、バックエンドで認証する方法を用意したいです。{{END}})FAF_CAL",
    R"FAF_CAL({{USR_O}}以下の技術ドキュメントを読み、要点を簡潔にまとめてください。{{USR_C}}{{AST_O}}承知しました。主な内容は次の通りです。
FastAPI では、これを OAuth2 を使用して構築できます。
ですが、ちょっとした必要な情報を探すために、長い仕様のすべてを読む必要はありません。
FastAPI が提供するツールを使って、セキュリティを制御してみましょう。
まずはこのコードを使って、どう動くか観察します。その後で、何が起こっているのか理解しましょう。
main.py を作成
python-multipart パッケージは、 uv add "fastapi[standard]" コマンドを実行すると FastAPI と一緒に自動的にインストールされます。
しかし、 uv add fastapi コマンドを使用する場合、 python-multipart パッケージはデフォルトでは含まれません。
手動でインストールするには、次のコマンドでプロジェクトに追加してください:
これは、 OAuth2 が username と password を送信するために、「フォームデータ」を使うからです。
すでにピカピカの新しい「Authorize」ボタンがあります。
そして、あなたの path operation には、右上にクリックできる小さな鍵アイコンがあります。
それをクリックすると、 username と password （およびその他のオプションフィールド）を入力する小さな認可フォームが表示されます:
フォームに何を入力しても、まだうまくいきません。ですが、これから動くようになります。
もちろんエンドユーザーのためのフロントエンドではありません。しかし、すべてのAPIをインタラクティブにドキュメント化するための素晴らしい自動ツールです。
フロントエンドチームはこれを利用できます (また、あなたも利用できます) 。
サードパーティのアプリケーションやシステムでも使用可能です。
また、同じアプリケーションのデバッグ、チェック、テストのためにも利用できます。
password フロー
では、少し話を戻して、どうなっているか理解しましょう。
password の「フロー」は、OAuth2で定義されているセキュリティと認証を扱う方法 (「フロー」) の1つです。
OAuth2は、バックエンドやAPIがユーザーを認証するサーバーから独立したものとして設計されていました。
しかし、この場合、同じ FastAPI アプリケーションがAPIと認証を処理します。{{END}})FAF_CAL",
    R"FAF_CAL({{USR_O}}以下の技術ドキュメントを読み、要点を簡潔にまとめてください。{{USR_C}}{{AST_O}}承知しました。主な内容は次の通りです。
ユーザーはフロントエンドで username と password を入力し、 Enter を押します。
フロントエンド (ユーザーのブラウザで実行中) は、 username と password をAPIの特定のURL ( tokenUrl="token" で宣言された) に送信します。
APIは username と password をチェックし、「トークン」を返却します (まだ実装していません)。
「トークン」はただの文字列であり、あとでこのユーザーを検証するために使用します。
通常、トークンは時間が経つと期限切れになるように設定されています。
トークンが期限切れの場合は、再度ログインする必要があります。
トークンが盗まれたとしても、リスクは低いです。永久キーのように永遠に機能するものではありません（ほとんどの場合）。
フロントエンドはそのトークンを一時的にどこかに保存します。
ユーザーがフロントエンドでクリックして、フロントエンドのWebアプリの別のセクションに移動します。
フロントエンドはAPIからさらにデータを取得する必要があります。
したがって、APIで認証するため、HTTPヘッダー Authorization に Bearer の文字列とトークンを加えた値を送信します。
トークンに foobar が含まれている場合、 Authorization ヘッダーの内容は次のようになります: Bearer foobar 。
FastAPI の OAuth2PasswordBearer
FastAPI は、これらのセキュリティ機能を実装するために、抽象度の異なる複数のツールを提供しています。
この例では、 Bearer トークンを使用して OAuth2 を Password フローで使用します。これには OAuth2PasswordBearer クラスを使用します。
「bearer」トークンが、唯一の選択肢ではありません。
あなたがOAuth2の専門家で、あなたのニーズに適した別のオプションがある理由を正確に知っている場合を除き、ほとんどのユースケースに最適かもしれません。
その場合、 FastAPI はそれを構築するためのツールも提供します。
OAuth2PasswordBearer クラスのインスタンスを作成する時に、パラメーター tokenUrl を渡します。このパラメーターには、クライアント (ユーザーのブラウザで動作するフロントエンド) がトークンを取得するために username と password を送信するURLを指定します。{{END}})FAF_CAL",
    R"FAF_CAL({{USR_O}}다음 기술 문서를 읽고 핵심 내용을 간단히 요약해 주세요.{{USR_C}}{{AST_O}}네, 문서의 주요 내용은 다음과 같습니다.
가장 단순한 FastAPI 파일은 다음과 같이 보일 것입니다:
FastAPI에는 VS Code(및 Cursor)를 위한 공식 확장이 있으며, 에디터에서 바로 경로 처리 탐색기, 경로 처리 검색, 테스트에서의 CodeLens 탐색(테스트에서 정의로 이동), FastAPI Cloud 배포와 로그를 포함한 많은 기능을 제공합니다.
출력되는 줄들 중에는 아래와 같은 내용이 있습니다:
해당 줄은 로컬 머신에서 애플리케이션이 서비스되는 URL을 보여줍니다.
아래와 같은 JSON 응답을 볼 수 있습니다:
대화형 API 문서
자동 대화형 API 문서를 볼 수 있습니다 (Swagger UI 제공):
대안 API 문서
대안 자동 문서를 볼 수 있습니다 (ReDoc 제공):
FastAPI 는 API를 정의하기 위한 OpenAPI 표준을 사용하여 여러분의 모든 API를 이용해 "스키마"를 생성합니다.
"스키마"는 무언가의 정의 또는 설명입니다. 이를 구현하는 코드가 아니라 추상적인 설명일 뿐입니다.
API "스키마"
이 경우, OpenAPI는 여러분의 API 스키마를 어떻게 정의하는지 지시하는 규격입니다.
이 스키마 정의는 API 경로, 가능한 매개변수 등을 포함합니다.
데이터 "스키마"
"스키마"라는 용어는 JSON처럼 어떤 데이터의 형태를 나타낼 수도 있습니다.
이러한 경우 JSON 속성, 가지고 있는 데이터 타입 등을 뜻합니다.
OpenAPI와 JSON 스키마
OpenAPI는 여러분의 API에 대한 API 스키마를 정의합니다. 또한 이 스키마는 JSON 데이터 스키마의 표준인 JSON 스키마 를 사용하여 여러분의 API가 보내고 받는 데이터의 정의(또는 "스키마")를 포함합니다.
openapi.json 확인
가공되지 않은 OpenAPI 스키마가 어떻게 생겼는지 궁금하다면, FastAPI는 자동으로 여러분의 모든 API에 대한 설명과 함께 JSON (스키마)를 생성합니다.
다음과 같이 시작하는 JSON을 확인할 수 있습니다:
OpenAPI의 용도
OpenAPI 스키마는 포함된 두 개의 대화형 문서 시스템을 제공합니다.
그리고 OpenAPI의 모든 것을 기반으로 하는 수십 가지 대안이 있습니다. FastAPI 로 빌드한 애플리케이션에 이러한 대안을 쉽게 추가 할 수 있습니다.
API와 통신하는 클라이언트(프론트엔드, 모바일, IoT 애플리케이션 등)를 위해 코드를 자동으로 생성하는 데도 사용할 수 있습니다.
pyproject.toml 에 애플리케이션 entrypoint 구성하기{{END}})FAF_CAL",
    R"FAF_CAL({{USR_O}}다음 기술 문서를 읽고 핵심 내용을 간단히 요약해 주세요.{{USR_C}}{{AST_O}}네, 문서의 주요 내용은 다음과 같습니다.
다음과 같이 pyproject.toml 파일에서 애플리케이션이 위치한 곳을 구성할 수 있습니다:
해당 entrypoint 는 fastapi 명령어에 다음과 같이 애플리케이션을 임포트하라고 알려줍니다:
그럼 entrypoint 를 다음과 같이 설정합니다:
fastapi dev 를 경로 또는 --entrypoint CLI 옵션과 함께 사용하기
fastapi dev 명령어에 파일 경로를 전달할 수도 있으며, 그러면 사용할 FastAPI 애플리케이션 객체를 추정합니다:
또는 fastapi dev 명령어에 --entrypoint 옵션을 전달할 수도 있습니다:
하지만 매번 fastapi 명령어를 호출할 때마다 올바른 path\entrypoint를 전달해야 합니다.
또한 다른 도구들, 예를 들어 VS Code 확장이나 FastAPI Cloud가 이를 찾지 못할 수 있으므로, pyproject.toml 의 entrypoint 를 사용하는 것을 권장합니다.
애플리케이션 배포하기(선택 사항)
선택적으로 FastAPI 애플리케이션을 FastAPI Cloud에 단 한 번의 명령어로 배포할 수 있습니다. 🚀
CLI가 여러분의 FastAPI 애플리케이션을 자동으로 감지하고 클라우드에 배포합니다. 로그인되어 있지 않다면 브라우저가 열려 인증 과정을 완료합니다.
이게 전부입니다! 이제 해당 URL에서 애플리케이션에 접근할 수 있습니다. ✨
단계별 요약
1 단계: FastAPI 임포트
FastAPI 는 여러분의 API를 위한 모든 기능을 제공하는 파이썬 클래스입니다.
FastAPI 는 Starlette 를 직접 상속하는 클래스입니다.
FastAPI 로 Starlette의 모든 기능을 사용할 수 있습니다.
2 단계: FastAPI "인스턴스" 생성
여기에서 app 변수는 FastAPI 클래스의 "인스턴스"가 됩니다.
이것은 여러분의 모든 API를 생성하기 위한 상호작용의 주요 지점이 될 것입니다.
3 단계: 경로 처리 생성
여기서 "경로"는 첫 번째 / 부터 시작하는 URL의 뒷부분을 의미합니다.
"경로"는 일반적으로 "엔드포인트" 또는 "라우트"라고도 불립니다.
API를 설계할 때 "경로"는 "관심사"와 "리소스"를 분리하기 위한 주요한 방법입니다.
"작동(Operation)"은 HTTP "메소드" 중 하나를 나타냅니다.
HTTP 프로토콜에서는 이러한 "메소드"를 하나(또는 이상) 사용하여 각 경로와 통신할 수 있습니다.
API를 설계할 때 일반적으로 특정 행동을 수행하기 위해 특정 HTTP 메소드를 사용합니다.
그래서 OpenAPI에서는 각 HTTP 메소드들을 "작동"이라 부릅니다.{{END}})FAF_CAL",
    R"FAF_CAL({{USR_O}}다음 기술 문서를 읽고 핵심 내용을 간단히 요약해 주세요.{{USR_C}}{{AST_O}}네, 문서의 주요 내용은 다음과 같습니다.
우리 역시 이제부터 메소드를 " 작동 "이라고 부를 것입니다.
경로 처리 데코레이터 정의
@app.get("/") 은 FastAPI 에게 바로 아래에 있는 함수가 다음으로 이동하는 요청을 처리한다는 것을 알려줍니다:
이 @something 문법은 파이썬에서 "데코레이터"라 부릅니다.
마치 예쁜 장식용(Decorative) 모자처럼(개인적으로 이 용어가 여기서 유래한 것 같습니다) 함수 맨 위에 놓습니다.
"데코레이터"는 아래 있는 함수를 받아 그것으로 무언가를 합니다.
우리의 경우, 이 데코레이터는 FastAPI 에게 아래 함수가 경로 / 의 get 작동 에 해당한다고 알려줍니다.
각 작동(HTTP 메소드)을 원하는 대로 사용해도 됩니다.
FastAPI 는 특정 의미를 강제하지 않습니다.
여기서 정보는 지침서일뿐 강제사항이 아닙니다.
예를 들어 GraphQL을 사용하는 경우, 일반적으로 POST 작동만 사용하여 모든 행동을 수행합니다.
4 단계: 경로 처리 함수 정의
다음은 우리의 " 경로 처리 함수 "입니다:
함수 : 는 "데코레이터" 아래에 있는 함수입니다 ( @app.get("/") 아래).
URL " / "에 대한 GET 작동을 사용하는 요청을 받을 때마다 FastAPI 에 의해 호출됩니다.
위의 예시에서 이 함수는 async (비동기) 함수입니다.
async def 을 이용하는 대신 일반 함수로 정의할 수 있습니다:
{ ../../docs src/first steps/tutorial0
보안 - 첫 단계
어떤 도메인에 backend API가 있다고 가정해 보겠습니다.
그리고 다른 도메인에 frontend 가 있거나, 같은 도메인의 다른 경로에 있거나(또는 모바일 애플리케이션에 있을 수도 있습니다).
그리고 frontend가 username 과 password 를 사용해 backend에 인증할 수 있는 방법이 필요하다고 해봅시다.
FastAPI 와 함께 OAuth2 를 사용해서 이를 구현할 수 있습니다.
하지만 필요한 작은 정보 조각들을 찾기 위해 길고 긴 전체 스펙을 읽느라 시간을 쓰지 않도록 하겠습니다.
보안을 처리하기 위해 FastAPI 가 제공하는 도구들을 사용해 봅시다.
어떻게 보이는지
먼저 코드를 그냥 사용해서 어떻게 동작하는지 보고, 그다음에 무슨 일이 일어나는지 이해하러 다시 돌아오겠습니다.
main.py 만들기
python-multipart 패키지는 uv add "fastapi[standard]" 명령을 실행하면 FastAPI 와 함께 자동으로 설치됩니다.{{END}})FAF_CAL",
    R"FAF_CAL({{USR_O}}다음 기술 문서를 읽고 핵심 내용을 간단히 요약해 주세요.{{USR_C}}{{AST_O}}네, 문서의 주요 내용은 다음과 같습니다.
하지만 uv add fastapi 명령을 사용하면 python-multipart 패키지가 기본으로 포함되지 않습니다.
수동으로 설치하려면, 프로젝트에 아래로 추가하세요:
이는 OAuth2 가 username 과 password 를 보내기 위해 "form data"를 사용하기 때문입니다.
반짝이는 새 "Authorize" 버튼이 이미 있습니다.
그리고 경로 처리 에는 오른쪽 상단에 클릭할 수 있는 작은 자물쇠가 있습니다.
그리고 이를 클릭하면 username 과 password (그리고 다른 선택적 필드들)를 입력할 수 있는 작은 인증 폼이 나타납니다:
폼에 무엇을 입력하든 아직은 동작하지 않습니다. 하지만 곧 여기까지 구현할 것입니다.
물론 이것은 최종 사용자를 위한 frontend는 아니지만, 모든 API를 대화형으로 문서화하는 훌륭한 자동 도구입니다.
frontend 팀(그게 본인일 수도 있습니다)이 사용할 수 있습니다.
서드파티 애플리케이션과 시스템에서도 사용할 수 있습니다.
그리고 동일한 애플리케이션을 디버그하고, 확인하고, 테스트하기 위해 본인이 사용할 수도 있습니다.
password 플로우
이제 조금 돌아가서 이것들이 무엇인지 이해해 봅시다.
password "flow"는 보안과 인증을 처리하기 위해 OAuth2에서 정의한 여러 방식("flows") 중 하나입니다.
OAuth2는 backend 또는 API가 사용자를 인증하는 서버와 독립적일 수 있도록 설계되었습니다.
하지만 이 경우에는 같은 FastAPI 애플리케이션이 API와 인증을 모두 처리합니다.
따라서, 단순화된 관점에서 다시 정리해보면:
사용자가 frontend에서 username 과 password 를 입력하고 Enter 를 누릅니다.
frontend(사용자의 브라우저에서 실행됨)는 해당 username 과 password 를 우리 API의 특정 URL로 보냅니다( tokenUrl="token" 로 선언됨).
API는 username 과 password 를 확인하고 "token"으로 응답합니다(아직 아무것도 구현하지 않았습니다).
"token"은 나중에 이 사용자를 검증하는 데 사용할 수 있는 어떤 내용이 담긴 문자열일 뿐입니다.
보통 token은 일정 시간이 지나면 만료되도록 설정합니다.
그래서 사용자는 나중에 어느 시점엔 다시 로그인해야 합니다.
그리고 token이 도난당하더라도 위험이 더 낮습니다. 대부분의 경우 영구적으로 항상 동작하는 키와는 다릅니다.
frontend는 그 token을 임시로 어딘가에 저장합니다.{{END}})FAF_CAL",
    R"FAF_CAL({{USR_O}}다음 기술 문서를 읽고 핵심 내용을 간단히 요약해 주세요.{{USR_C}}{{AST_O}}네, 문서의 주요 내용은 다음과 같습니다.
사용자가 frontend에서 클릭해서 frontend 웹 앱의 다른 섹션으로 이동합니다.
frontend는 API에서 더 많은 데이터를 가져와야 합니다.
하지만 그 특정 endpoint에는 인증이 필요합니다.
그래서 우리 API에 인증하기 위해 Authorization 헤더를, 값은 Bearer 에 token을 더한 형태로 보냅니다.
token에 foobar 가 들어 있다면 Authorization 헤더의 내용은 Bearer foobar 가 됩니다.
FastAPI 의 OAuth2PasswordBearer
FastAPI 는 이런 보안 기능을 구현하기 위해, 서로 다른 추상화 수준에서 여러 도구를 제공합니다.
이 예제에서는 OAuth2 의 Password 플로우와 Bearer token을 사용합니다. 이를 위해 OAuth2PasswordBearer 클래스를 사용합니다.
"bearer" token만이 유일한 선택지는 아닙니다.
하지만 이 사용 사례에는 가장 적합한 선택입니다.
또한 OAuth2 전문가로서 왜 다른 옵션이 더 적합한지 정확히 아는 경우가 아니라면, 대부분의 사용 사례에도 가장 적합할 가능성이 큽니다.
그런 경우를 위해서도 FastAPI 는 이를 구성할 수 있는 도구를 제공합니다.
OAuth2PasswordBearer 클래스의 인스턴스를 만들 때 tokenUrl 파라미터를 전달합니다. 이 파라미터에는 클라이언트(사용자의 브라우저에서 실행되는 frontend)가 token을 받기 위해 username 과 password 를 보낼 URL이 들어 있습니다.
여기서 tokenUrl="token" 은 아직 만들지 않은 상대 URL token 을 가리킵니다. 상대 URL이므로 ./token 과 동일합니다.
상대 URL을 사용하는 것은 프록시 뒤에서 같은 고급 사용 사례에서도 애플리케이션이 계속 동작하도록 보장하는 데 중요합니다.
이 파라미터는 그 endpoint / 경로 처리 를 만들지는 않지만, URL /token 이 클라이언트가 token을 얻기 위해 사용해야 할 URL이라고 선언합니다. 이 정보는 OpenAPI에 사용되고, 이어서 대화형 API 문서 시스템에서도 사용됩니다.
엄격한 "Pythonista"라면 token url 대신 tokenUrl 같은 파라미터 이름 스타일이 마음에 들지 않을 수도 있습니다.
이는 OpenAPI 스펙에서 사용하는 이름과 동일하게 맞춘 것이기 때문입니다. 그래서 이런 보안 스킴에 대해 더 조사해야 할 때, 그대로 복사해서 붙여 넣어 더 많은 정보를 찾을 수 있습니다.
oauth2 scheme 변수는 OAuth2PasswordBearer 의 인스턴스이지만, "callable"이기도 합니다.{{END}})FAF_CAL",
    R"FAF_CAL({{USR_O}}Прочитай фрагмент документации и кратко резюмируй основные шаги.{{USR_C}}{{AST_O}}Ниже приведено краткое содержание фрагмента:
Первые шаги
Самый простой файл FastAPI может выглядеть так:
Скопируйте это в файл main.py .
У FastAPI есть официальное расширение для VS Code (и Cursor), которое предоставляет множество функций, включая обозреватель операций пути, поиск операций пути, навигацию CodeLens в тестах (переход к определению из тестов), а также развертывание и логи FastAPI Cloud — всё из вашего редактора кода.
Запустите сервер в режиме реального времени:
В выводе будет строка примерно такого вида:
Эта строка показывает URL, по которому ваше приложение доступно на локальной машине.
Вы увидите JSON-ответ вида:
Интерактивная документация API
Вы увидите автоматически сгенерированную интерактивную документацию по API (предоставлено Swagger UI):
Альтернативная документация API
Вы увидите альтернативную автоматически сгенерированную документацию (предоставлено ReDoc):
FastAPI генерирует «схему» всего вашего API, используя стандарт OpenAPI для описания API.
«Схема» — это определение или описание чего-либо. Не код, который это реализует, а только абстрактное описание.
«Схема» API
В данном случае OpenAPI — это спецификация, которая определяет, как описывать схему вашего API.
Это определение схемы включает пути вашего API, возможные параметры, которые они принимают, и т.п.
«Схема» данных
Термин «схема» также может относиться к форме некоторых данных, например, к содержимому JSON.
В таком случае это будут атрибуты JSON, их типы данных и т.п.
OpenAPI и JSON Schema{{END}})FAF_CAL",
    R"FAF_CAL({{USR_O}}Прочитай фрагмент документации и кратко резюмируй основные шаги.{{USR_C}}{{AST_O}}Ниже приведено краткое содержание фрагмента:
OpenAPI определяет схему API для вашего API. И эта схема включает определения (или «схемы») данных, отправляемых и получаемых вашим API, с использованием стандарта JSON Schema для схем данных JSON.
Посмотрите openapi.json
Если вам интересно, как выглядит исходная схема OpenAPI, FastAPI автоматически генерирует JSON (схему) с описанием всего вашего API.
Вы увидите JSON, начинающийся примерно так:
Для чего нужен OpenAPI
Схема OpenAPI является основой для обеих включённых систем интерактивной документации.
Есть десятки альтернатив, все основаны на OpenAPI. Вы можете легко добавить любую из них в ваше приложение, созданное с FastAPI .
Вы также можете использовать её для автоматической генерации кода для клиентов, которые взаимодействуют с вашим API. Например, для фронтенд-, мобильных или IoT-приложений.
Настройте app entrypoint в pyproject.toml
Вы можете указать расположение вашего приложения в файле pyproject.toml , например:
Этот entrypoint подскажет команде fastapi , что приложение нужно импортировать так:
Если структура вашего кода выглядит так:
Тогда следует указать такой entrypoint :
fastapi dev с путём или с опцией CLI --entrypoint
Вы также можете передать путь к файлу в команду fastapi dev , и она попытается определить объект приложения FastAPI для использования:
Или вы можете передать опцию --entrypoint команде fastapi dev :
Но в этом случае вам придётся каждый раз помнить о передаче корректного пути/entrypoint при вызове команды fastapi .{{END}})FAF_CAL",
    R"FAF_CAL({{USR_O}}Прочитай фрагмент документации и кратко резюмируй основные шаги.{{USR_C}}{{AST_O}}Ниже приведено краткое содержание фрагмента:
Кроме того, другие инструменты могут его не найти, например Расширение VS Code или FastAPI Cloud, поэтому рекомендуется использовать entrypoint в pyproject.toml .
Разверните приложение (необязательно)
При желании вы можете развернуть своё приложение FastAPI в FastAPI Cloud одной командой. 🚀
CLI автоматически определит ваше приложение FastAPI и развернёт его в облаке. Если вы не вошли в систему, откроется браузер для завершения процесса аутентификации.
Готово! Теперь вы можете открыть своё приложение по этому URL. ✨
Рассмотрим поэтапно
Шаг 1: импортируйте FastAPI
FastAPI — это класс на Python, который предоставляе
Безопасность — первые шаги
Представим, что у вас есть бэкенд API на некотором домене.
И у вас есть фронтенд на другом домене или на другом пути того же домена (или в мобильном приложении).
И вы хотите, чтобы фронтенд мог аутентифицироваться на бэкенде, используя имя пользователя и пароль .
Мы можем использовать OAuth2 , чтобы построить это с FastAPI .
Но давайте сэкономим вам время на чтение всей длинной спецификации в поисках тех небольших фрагментов информации, которые вам нужны.
Воспользуемся инструментами, предоставленными FastAPI , чтобы работать с безопасностью.
Как это выглядит
Сначала просто воспользуемся кодом и посмотрим, как он работает, а затем вернемся и разберемся, что происходит.
Создание main.py
Скопируйте пример в файл main.py :
Пакет python-multipart автоматически устанавливается вместе с FastAPI , когда вы запускаете команду uv add "fastapi[standard]" .{{END}})FAF_CAL",
    R"FAF_CAL({{USR_O}}Прочитай фрагмент документации и кратко резюмируй основные шаги.{{USR_C}}{{AST_O}}Ниже приведено краткое содержание фрагмента:
Однако, если вы используете команду uv add fastapi , пакет python-multipart по умолчанию не включается.
Чтобы установить его вручную, добавьте его в ваш проект с помощью:
Это связано с тем, что OAuth2 использует «данные формы» для отправки username и password .
Запустите пример командой:
Вы увидите примерно следующее:
/// tip Кнопка авторизации!
У вас уже появилась новая кнопка «Authorize».
А у вашей операции пути в правом верхнем углу есть маленький замочек, на который можно нажать.
Если нажать на нее, появится небольшая форма авторизации, в которую нужно ввести username и password (и другие необязательные поля):
Неважно, что вы введете в форму — пока это не будет работать. Но мы скоро до этого дойдем.
Конечно, это не фронтенд для конечных пользователей, но это отличный автоматический инструмент для интерактивного документирования всего вашего API.
Им может пользоваться команда фронтенда (которой можете быть и вы сами).
Им могут пользоваться сторонние приложения и системы.
И им также можете пользоваться вы сами, чтобы отлаживать, проверять и тестировать то же самое приложение.
« password flow» (аутентификация по паролю)
Теперь давайте немного вернемся и разберемся, что это все такое.
« password flow» — это один из способов («flows»), определенных в OAuth2, для обеспечения безопасности и аутентификации.
OAuth2 был спроектирован так, чтобы бэкенд или API были независимы от сервера, который аутентифицирует пользователя.{{END}})FAF_CAL",
    R"FAF_CAL({{USR_O}}Прочитай фрагмент документации и кратко резюмируй основные шаги.{{USR_C}}{{AST_O}}Ниже приведено краткое содержание фрагмента:
Но в нашем случае одно и то же приложение FastAPI будет работать и с API, и с аутентификацией.
Итак, рассмотрим это с упрощенной точки зрения:
Пользователь вводит на фронтенде username и password и нажимает Enter .
Фронтенд (работающий в браузере пользователя) отправляет эти username и password на конкретный URL в нашем API (объявленный с tokenUrl="token" ).
API проверяет этот username и password и отвечает «токеном» (мы еще ничего из этого не реализовали).
«Токен» — это просто строка с некоторым содержимым, которое мы сможем позже использовать для проверки этого пользователя.
Обычно у токена установлен срок действия: он истекает через некоторое время.
Поэтому пользователю придется снова войти в систему в какой‑то момент.
И если токен украдут, риск меньше: это не постоянный ключ, который будет работать вечно (в большинстве случаев).
Фронтенд временно где‑то хранит этот токен.
Пользователь кликает во фронтенде, чтобы перейти в другой раздел веб‑приложения.
Фронтенду нужно получить дополнительные данные из API.
Но для этого для конкретной конечной точки нужна аутентификация.
Поэтому, чтобы аутентифицироваться в нашем API, он отправляет HTTP-заголовок Authorization со значением Bearer плюс сам токен.
Если токен содержит foobar , то содержимое заголовка Authorization будет: Bearer foobar .
Класс OAuth2PasswordBearer в FastAPI
FastAPI предоставляет несколько средств на разных уровнях абстракции для реализации этих функций безопасности.
В этом примере мы будем использовать OAuth2 , с потоком Pa{{END}})FAF_CAL",
    R"FAF_CAL({{USR_O}}اقرأ المقطع التالي من التوثيق التقني ولخّص النقاط الأساسية بإيجاز.{{USR_C}}{{AST_O}}فيما يلي ملخص النقاط الرئيسية:
مقدمة في لغات البرمجة وأدوات المطور الحديثة
مرحبًا بك، أيها المطور المستقبلي! 👋 هل يمكنني أن أخبرك بشيء لا يزال يمنحني قشعريرة في كل يوم؟ أنت على وشك اكتشاف أن البرمجة ليست مجرد أجهزة كمبيوتر – بل هي امتلاك قوى خارقة حقيقية لتحويل أفكارك الجامحة إلى واقع!
هل تعرف ذلك اللحظة عندما تستخدم تطبيقك المفضل ويسير كل شيء بسلاسة تامة؟ عندما تضغط على زر ويحدث شيء سحري تمامًا يجعلك تقول "واو، كيف فعلوا ذلك؟" حسنًا، شخص مثلك بالضبط – ربما يجلس في مقهاه المفضل الساعة 2 صباحًا مع إسبريسو ثالث – كتب الكود الذي صنع تلك السحر. وهنا ما سيذهلك: بنهاية هذا الدرس، لن تفهم فقط كيف فعلوا ذلك، بل ستتوق لتجربته بنفسك!
انظر، أنا أتفهم تمامًا إذا شعرت أن البرمجة مخيفة الآن. عندما بدأت لأول مرة، كنت أعتقد حقًا أنك تحتاج لأن تكون عبقريًا في الرياضيات أو قد كنت تبرمج منذ أن كان عمرك خمس سنوات. لكن إليك ما غيّر تمامًا نظرتي: البرمجة تشبه تمامًا تعلم إجراء محادثات في لغة جديدة. تبدأ بـ "مرحبًا" و"شكرًا"، ثم تتعلم كيف تطلب قهوة، وقبل أن تعرف ذلك، تكون تجري مناقشات فلسفية عميقة! ولكن في هذه الحالة، تجري محادثات مع أجهزة الكمبيوتر، وبصراحة؟ إنهم أكثر شركاء المحادثة صبرًا على الإطلاق – لا يحكمون على أخطائك وأبدًا متحمسون لتجربة المحاولة مرة أخرى!{{END}})FAF_CAL",
    R"FAF_CAL({{USR_O}}اقرأ المقطع التالي من التوثيق التقني ولخّص النقاط الأساسية بإيجاز.{{USR_C}}{{AST_O}}فيما يلي ملخص النقاط الرئيسية:
اليوم، سوف نستكشف الأدوات الرائعة التي تجعل تطوير الويب الحديث ليس ممكنًا فقط، بل مدمنًا بشدة. أتحدث عن نفس المحررات والمتصفحات وسير العمل التي يستخدمها المطورون في Netflix وSpotify وأستوديو التطبيقات المستقلة المفضل لديك يوميًا. وهذه هي النقطة التي ستجعلك ترقص فرحًا: معظم هذه الأدوات الاحترافية والمعتمدة من الصناعة هي مجانية بالكامل!
ملخص مرئي بواسطة Tomomi Imura
قبل أن نبدأ في الأشياء الممتعة، أنا فضولي – ما الذي تعرفه فعلاً عن هذا العالم البرمجي؟ وصدقني، إذا كنت تنظر إلى هذه الأسئلة وتفكر "ليس لدي أدنى فكرة عن أي من هذا"، هذا ليس مجرد مقبول، بل مثالي! هذا يعني أنك في المكان الصحيح تمامًا. اعتبر هذا الاختبار كتمرين الإحماء قبل التمرين – نحن فقط ندفّئ عضلات الدماغ!
المغامرة التي سنخوضها معًا
حسنًا، أنا فعلاً متحمس جدًا لما سنستكشفه اليوم! حقًا، أتمنى لو أستطيع رؤية وجهك عندما تبدأ بعض هذه المفاهيم في أن تتضح لك. هذه هي الرحلة الرائعة التي سنخوضها معًا:
ما هي البرمجة في الواقع (ولماذا هي الأروع على الإطلاق!) – سوف نكتشف كيف أن الكود هو السحر الخفي الذي يدعم كل شيء حولك، من ذلك المنبه الذي يعرف بطريقة ما أنه صباح الاثنين إلى الخوارزمية التي تنسق توصيات Netflix الخاصة بك بشكل مثالي
لغات البرمجة وشخصياتها المدهشة – تخيل دخولك حفلة حيث كل شخص يمتلك قوى خارقة مختلفة تمامًا وطرقًا متنوعة لحل المشكلات. هذا هو عالم لغات البرمجة، وسوف تحب التعرف عليهم!
اللبنات الأساسية التي تجعل السحر الرقمي يحدث – اعتبرها كأطقم LEGO الإبداعية المطلقة. بمجرد أن تفهم كيف ترتبط هذه القطع معًا، ستدرك أنك تستطيع بناء أي شيء تحلم به خيالك{{END}})FAF_CAL",
    R"FAF_CAL({{USR_O}}اقرأ المقطع التالي من التوثيق التقني ولخّص النقاط الأساسية بإيجاز.{{USR_C}}{{AST_O}}فيما يلي ملخص النقاط الرئيسية:
أدوات احترافية ستجعلك تشعر وكأنك حصلت للتو على عصا الساحر – أنا لا أبالغ هنا – هذه الأدوات ستجعلك تشعر حقًا بأن لديك قوى خارقة، وأفضل جزء؟ إنها نفس الأدوات التي يستخدمها المحترفون!
💡 إليك الأمر : لا تفكر حتى بمحاولة حفظ كل شيء اليوم! الآن، أريدك فقط أن تشعر بتلك الشرارة من الحماسة حول ما هو ممكن. التفاصيل ستتثبت تلقائيًا بينما نمارس معًا – هكذا يحدث التعلم الحقيقي!
يمكنك أخذ هذا الدرس على Microsoft Learn!
إذًا ما هو البرمجة بالضبط؟
حسنًا، دعنا نتناول سؤال المليون دولار: ما هي البرمجة، حقًا؟
سأعطيك قصة غيرت تمامًا كيف أفكر في هذا الموضوع. الأسبوع الماضي، كنت أحاول أن أشرح لأمي كيف تستخدم جهاز التحكم عن بعد الجديد للتلفاز الذكي الخاص بنا. وجدت نفسي أقول أشياء مثل "اضغطي على الزر الأحمر، لكن ليس الزر الأحمر الكبير، الزر الأحمر الصغير على اليسار... لا، اليسار الآخر... حسنًا، الآن اضغطيه لمدة ثانيتين، ليس واحدة، وليس ثلاث..." هل يبدو مألوفًا؟ 😅
هذا هو البرمجة! إنها فن إعطاء تعليمات مفصلة للغاية، خطوة بخطوة لشيء قوي لكنه يحتاج لأن يُوضّح كل شيء بشكل دقيق. باستثناء أنك لا تشرح لأمك (التي يمكنها أن تسأل "أي زر أحمر؟!"), بل تشرح لجهاز كمبيوتر (الذي يفعل بالضبط ما تقوله، حتى وإن لم يكن ما تقصده تمامًا).
وهذا ما أذهلني عندما تعلمت هذا لأول مرة: أجهزة الكمبيوتر في جوهرها بسيطة جدًا. فهي تفهم فقط شيئان – 1 و 0، وهو في الأساس "نعم" و "لا" أو "تشغيل" و "إيقاف". هذا كل شيء! لكن هنا يكمن السحر – لا نحتاج لأن نتحدث بالأصفار والواحدات كما في فيلم The Matrix. هنا تأتي لغات البرمجة لإنقاذنا. إنها مثل أفضل مترجم في العالم يأخذ أف{{END}})FAF_CAL",
    R"FAF_CAL({{USR_O}}اقرأ المقطع التالي من التوثيق التقني ولخّص النقاط الأساسية بإيجاز.{{USR_C}}{{AST_O}}فيما يلي ملخص النقاط الرئيسية:
مرحبًا بك، أيها المطور المستقبلي! 👋 هل أنت مستعد للانضمام إلى ملايين المبرمجين حول العالم؟ أنا متحمس جدًا لتعريفك بـ GitHub – فكر فيه كأنه منصة التواصل الاجتماعي للمبرمجين، ولكن بدلاً من مشاركة صور الغداء، نحن نشارك الأكواد ونبني أشياء مذهلة معًا!
ما يدهشني حقًا هو أن كل تطبيق على هاتفك، وكل موقع تزوره، ومعظم الأدوات التي ستتعلم استخدامها تم بناؤها بواسطة فرق من المطورين الذين يتعاونون على منصات مثل GitHub. تطبيق الموسيقى الذي تحبه؟ شخص مثلك ساهم فيه. اللعبة التي لا تستطيع التوقف عن لعبها؟ نعم، ربما تم بناؤها بالتعاون عبر GitHub. والآن ستتعلم كيف تكون جزءًا من هذا المجتمع الرائع!
أعلم أن هذا قد يبدو كثيرًا في البداية – أذكر تمامًا عندما نظرت لأول مرة إلى صفحة GitHub الخاصة بي وقلت "ما هذا بحق السماء؟". ولكن إليك الأمر: كل مطور بدأ تمامًا من حيث أنت الآن. بنهاية هذا الدرس، سيكون لديك مستودع GitHub خاص بك (فكر فيه كأنه معرض مشاريعك الشخصي في السحابة)، وستعرف كيف تحفظ عملك، وتشاركه مع الآخرين، وحتى تساهم في مشاريع يستخدمها الملايين.
سنخوض هذه الرحلة معًا، خطوة بخطوة. لا استعجال، لا ضغط – فقط أنت وأنا وبعض الأدوات الرائعة التي ستصبح أصدقائك الجدد!
رسم توضيحي بواسطة Tomomi Imura
قبل أن نغوص في الأمور المثيرة حقًا، دعنا نجهز جهاز الكمبيوتر الخاص بك لبعض السحر مع GitHub! فكر في هذا كأنه تنظيم أدواتك الفنية قبل إنشاء تحفة فنية – وجود الأدوات المناسبة يجعل كل شيء أكثر سلاسة ومتعة.{{END}})FAF_CAL",
    R"FAF_CAL({{USR_O}}اقرأ المقطع التالي من التوثيق التقني ولخّص النقاط الأساسية بإيجاز.{{USR_C}}{{AST_O}}فيما يلي ملخص النقاط الرئيسية:
سأرشدك شخصيًا خلال كل خطوة من خطوات الإعداد، وأعدك أن الأمر ليس مخيفًا كما قد يبدو للوهلة الأولى. إذا لم تفهم شيئًا على الفور، فهذا طبيعي تمامًا! أذكر تمامًا عندما كنت أعد بيئة التطوير الأولى لي وشعرت وكأنني أحاول قراءة رموز هيروغليفية قديمة. كل مطور مر بنفس ما تمر به الآن، متسائلًا إذا كان يفعل ذلك بشكل صحيح. تنبيه: إذا كنت هنا تتعلم، فأنت بالفعل تفعل ذلك بشكل صحيح! 🌟
تتبع العمل الذي تقوم به على جهازك
العمل على المشاريع مع الآخرين
كيفية المساهمة في البرمجيات مفتوحة المصدر
دعنا نجهز جهاز الكمبيوتر الخاص بك لبعض السحر مع GitHub! لا تقلق – هذا الإعداد شيء تحتاج إلى القيام به مرة واحدة فقط، وبعدها ستكون جاهزًا طوال رحلتك البرمجية.
حسنًا، لنبدأ بالأساسيات! أولاً، نحتاج إلى التحقق مما إذا كان Git مثبتًا بالفعل على جهازك. Git يشبه وجود مساعد ذكي جدًا يتذكر كل تغيير تقوم به في الكود الخاص بك – أفضل بكثير من الضغط على Ctrl+S كل ثانيتين (كلنا مررنا بذلك!).
دعنا نرى ما إذا كان Git مثبتًا بالفعل عن طريق كتابة هذا الأمر السحري في الطرفية:
إذا لم يكن Git مثبتًا بعد، لا تقلق! فقط توجه إلى تنزيل Git وقم بتحميله. بمجرد تثبيته، نحتاج إلى تعريف Git بك بشكل صحيح:
💡 الإعداد لأول مرة : هذه الأوامر تخبر Git من أنت. سيتم إرفاق هذه المعلومات بكل عملية حفظ تقوم بها، لذا اختر اسمًا وبريدًا إلكترونيًا تشعر بالراحة في مشاركتهما علنًا.
للتحقق مما إذا كان Git قد تم تكوينه بالفعل، يمكنك كتابة:
ستحتاج أيضًا إلى حساب GitHub، ومحرر أكواد (مثل Visual Studio Code)، وستحتاج إلى فتح الطرفية (أو: موجه الأوامر).{{END}})FAF_CAL",
    R"FAF_CAL({{USR_O}}اقرأ المقطع التالي من التوثيق التقني ولخّص النقاط الأساسية بإيجاز.{{USR_C}}{{AST_O}}فيما يلي ملخص النقاط الرئيسية:
توجه إلى github.com وأنشئ حسابًا إذا لم تكن قد فعلت ذلك بالفعل، أو قم بتسجيل الدخول واملأ ملفك الشخصي.
💡 نصيحة حديثة : فكر في إعداد مفاتيح SSH أو استخدام GitHub CLI لتسهيل المصادقة بدون كلمات مرور.
✅ GitHub ليس مستودع الأكواد الوحيد في العالم؛ هناك آخرون، ولكن GitHub هو الأكثر شهرة.
ستحتاج إلى مجلد يحتوي على مشروع كود على جهازك المحلي (الكمبيوتر المحمول أو الكمبيوتر الشخصي)، ومستودع عام على GitHub، والذي سيعمل كمثال على كيفية المساهمة في مشاريع الآخرين.
الحفاظ على أمان الكود الخاص بك
دعنا نتحدث عن الأمان للحظة – ولكن لا تقلق، لن نثقل عليك بأشياء مخيفة! فكر في هذه الممارسات الأمنية كأنها قفل سيارتك أو منزلك. إنها عادات بسيطة تصبح{{END}})FAF_CAL",
};

inline constexpr size_t kCalibrationDocCount = sizeof(kCalibrationDocs) / sizeof(kCalibrationDocs[0]);

}  // namespace faf::act_pca_corpus
