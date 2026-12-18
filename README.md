# tinycoder

**Build a real coding agent from scratch, one small step at a time.**

Coding agents look like magic. They are not. At the core there is a loop of about 30 lines. Everything else (editing files safely, asking before running commands, managing the context window, sub-agents, evals) is a set of ideas you can learn one at a time.

tinycoder builds a working coding agent in plain Python, in numbered steps. Each step is **one runnable file** that adds exactly one idea to the previous step, so you can diff any two steps and see what changed.

[Türkçe](#türkçe)

## Steps

| Step | What you add | Idea |
| --- | --- | --- |
| [01 chat](steps/01_chat/agent.py) | A chat loop | The API is stateless: you resend the conversation every turn |
| [02 first tool](steps/02_first_tool/agent.py) | The agent loop + `read_file` | An agent is a chat loop that runs tools until the model stops asking |
| [03 file tools](steps/03_file_tools/agent.py) | `list_files`, `write_file`, `edit_file` | Precise edits: replace a snippet that must match exactly once |
| [04 bash and approval](steps/04_bash_and_approval/agent.py) | `bash` + human approval | Reads are free, changes need a yes |
| [05 streaming](steps/05_streaming/agent.py) | Live output | Print as the model writes; the SDK still assembles the full message |
| [06 project memory](steps/06_project_memory/agent.py) | System prompt + `AGENTS.md` | Tell the model where it is and how this repo works |
| [07 caching and cost](steps/07_caching_and_cost/agent.py) | Prompt caching, token and cost tracking | Never edit old messages: an unchanged prefix is read from cache |
| [08 compaction](steps/08_compaction/agent.py) | Summarize and start fresh | Never shrink history in place: start a new conversation from a summary |
| [09 planning](steps/09_planning/agent.py) | A todo tool | Writing the plan down is what keeps long tasks on track |
| [10 sub-agents](steps/10_subagents/agent.py) | `delegate` | Reading goes to a fresh context; only the report comes back |
| [11 sandbox](steps/11_sandbox/agent.py) | Workspace guard, no secrets, OS sandbox | Limits that hold even when the user approves everything |
| [12 evals](steps/12_evals/evals.py) | Task suite with check scripts | Measure pass rate, cost and time before and after every change |

## Run it

You need Python 3.10+ and a Claude API key.

```sh
git clone https://github.com/YusufDrymz/tinycoder && cd tinycoder
python -m venv .venv && source .venv/bin/activate
pip install anthropic
export ANTHROPIC_API_KEY=...        # from console.anthropic.com
python steps/11_sandbox/agent.py     # the complete agent
```

Try: *"List the files here, then add a test for edit_file in tests/test_steps.py and run it."*

Measure it on the eval tasks (needs `pip install pytest`, costs a few cents):

```sh
python steps/12_evals/evals.py --runs 3
```

See what one step adds:

```sh
diff steps/03_file_tools/agent.py steps/04_bash_and_approval/agent.py
```

## Tests

Every step is tested offline with a scripted fake model, so no API key is needed:

```sh
pip install pytest && pytest -q
```

## Why another one?

Most "build your own agent" posts stop at the loop. The loop is the easy part. What makes an agent you can trust with your repository is everything after it: edits that cannot hit the wrong line, approval before side effects, a context window that does not overflow, and a way to measure whether a change made the agent better. tinycoder goes all the way there, and keeps each step small enough to read in one sitting.

## License

MIT

---

## Türkçe

**Gerçek bir coding agent'ı sıfırdan, küçük adımlarla yaz.**

Coding agent'lar sihir gibi görünür ama değildir. Merkezde yaklaşık 30 satırlık bir döngü vardır. Geri kalan her şey (dosyaları güvenle düzenlemek, komut çalıştırmadan önce sormak, context penceresini yönetmek, sub-agent'lar, eval'lar) tek tek öğrenilebilecek fikirlerdir.

tinycoder, düz Python ile çalışan bir coding agent'ı numaralı adımlarla inşa eder. Her adım, öncekine tam olarak **bir fikir** ekleyen ve tek başına çalışan **tek bir dosyadır**. İki adım arasında `diff` alarak neyin değiştiğini görebilirsin.

### Adımlar

| Adım | Eklenen | Fikir |
| --- | --- | --- |
| 01 chat | Sohbet döngüsü | API durumsuzdur, konuşmanın tamamı her turda yeniden gönderilir |
| 02 first tool | Agent döngüsü + `read_file` | Agent, model istemeyi bırakana kadar tool çalıştıran bir sohbet döngüsüdür |
| 03 file tools | `list_files`, `write_file`, `edit_file` | Hassas düzenleme: değiştirilecek parça dosyada tam bir kez geçmelidir |
| 04 bash and approval | `bash` + kullanıcı onayı | Okumak serbest, değiştirmek onay ister |
| 05 streaming | Canlı çıktı | Model yazarken ekrana bas; tam mesajı SDK yine birleştirir |
| 06 project memory | Sistem prompt'u + `AGENTS.md` | Modele nerede olduğunu ve bu reponun nasıl çalıştığını söyle |
| 07 caching and cost | Prompt cache, token ve maliyet takibi | Eski mesajları asla değiştirme: değişmeyen baş kısım cache'ten okunur |
| 08 compaction | Özetle ve yeniden başla | Geçmişi yerinde küçültme, özetten yeni konuşma başlat |
| 09 planning | Yapılacaklar tool'u | Planı yazıya dökmek uzun işleri yolda tutar |
| 10 sub-agents | `delegate` | Okuma temiz bir context'e gider, geriye yalnızca rapor döner |
| 11 sandbox | Çalışma dizini sınırı, secret'sız shell, OS sandbox'ı | Kullanıcı her şeye onay verse bile geçerli olan sınırlar |
| 12 evals | Denetim script'li görev seti | Her değişiklikten önce ve sonra başarı oranını, maliyeti ve süreyi ölç |

### Çalıştırma

Python 3.10+ ve bir Claude API anahtarı gerekir. Kurulum komutları yukarıdaki İngilizce bölümle aynıdır. Testler sahte bir modelle çalıştığı için API anahtarı istemez: `pytest -q`.

### Lisans

MIT
