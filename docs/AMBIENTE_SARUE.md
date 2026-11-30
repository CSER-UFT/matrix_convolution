# Ambiente de execução — servidor Saruê

Registro extraído do `environment.txt` da campanha `-O0` (28/10/2026). As cinco campanhas foram executadas no mesmo servidor, com o mesmo commit, as mesmas entradas e as mesmas condições; apenas `CFLAGS` e as datas diferem.

## Parâmetros da campanha

```text
condor_slot=slot1
profile=--full
repetitions=10
min_time_per_execution=0.2
min_reps_per_execution=3
energy_enabled=1
energy_min_time_per_execution=1.0
idle_seconds=20
sizes=512 1024 2048
conv_dists=0 1 2 gemm_dists=0 1
kernels=3 5 7 kernel_types=rand gauss sobel conv_steps=1 2 3
blocks=8 16 32 64 128 gemm_steps=1 2 4
cpu=3
cpus_allowed=0-63
smt_siblings=3
cpu_governor=powersave
allow_nonperformance_governor=1
turbo=intel_pstate/no_turbo=1
scaling_cur_freq_khz=1289292
scaling_max_freq_khz=2400000
aslr_disabled=yes
nmi_watchdog_original=1
nmi_watchdog_during_run=1
perf_event_paranoid=0
loadavg=0.18 0.34 0.27 1/289 3936915
perf_scope=kernel_only (perf stat --delay=-1 --control)
p1_events=instructions:u,cycles:u,cache-references:u,cache-misses:u
p2_events=branches:u,branch-misses:u,L1-dcache-load-misses:u,LLC-load-misses:u
p3_events=power/energy-pkg/
input_manifest_sha256=25dcdaeabf866e38321031d645b05a9a035254fe3d61e488b7283fbc650e2d20
git_commit=11320202c93b34db77950b06fcacc751c66167a4
```

## Compilador

```text
gcc (Ubuntu 9.4.0-1ubuntu1~20.04.2) 9.4.0
CFLAGS=-O0 -march=native -g -std=c11 -D_POSIX_C_SOURCE=200809L -Wall -Wextra -Wpedantic
  -march=                     		ivybridge
  -mtune=                     		ivybridge
```

## Sistema e processador

```text
Linux 5.4.0-216-generic #236-Ubuntu SMP Fri Apr 11 19:53:21 UTC 2025 x86_64 x86_64 x86_64 GNU/Linux
perf version 5.15.178
Architecture:                       x86_64
CPU op-mode(s):                     32-bit, 64-bit
Byte Order:                         Little Endian
Address sizes:                      46 bits physical, 48 bits virtual
CPU(s):                             4
On-line CPU(s) list:                0-3
Thread(s) per core:                 1
Core(s) per socket:                 4
Socket(s):                          1
NUMA node(s):                       1
Vendor ID:                          GenuineIntel
CPU family:                         6
Model:                              62
Model name:                         Intel(R) Xeon(R) CPU E5-2407 v2 @ 2.40GHz
Stepping:                           4
CPU MHz:                            1218.113
CPU max MHz:                        2400.0000
CPU min MHz:                        1200.0000
BogoMIPS:                           4788.47
Virtualization:                     VT-x
L1d cache:                          128 KiB
L1i cache:                          128 KiB
L2 cache:                           1 MiB
L3 cache:                           10 MiB
NUMA node0 CPU(s):                  0-3
Vulnerability Gather data sampling: Not affected
Vulnerability Itlb multihit:        KVM: Mitigation: Split huge pages
Vulnerability L1tf:                 Mitigation; PTE Inversion; VMX conditional cache flushes, SMT disabled
Vulnerability Mds:                  Mitigation; Clear CPU buffers; SMT disabled
Vulnerability Meltdown:             Mitigation; PTI
Vulnerability Mmio stale data:      Unknown: No mitigations
Vulnerability Retbleed:             Not affected
Vulnerability Spec store bypass:    Mitigation; Speculative Store Bypass disabled via prctl and seccomp
Vulnerability Spectre v1:           Mitigation; usercopy/swapgs barriers and __user pointer sanitization
Vulnerability Spectre v2:           Mitigation; Retpolines; IBPB conditional; IBRS_FW; STIBP disabled; RSB filling; PBRSB-eIBRS Not affected; BHI Not affected
Vulnerability Srbds:                Not affected
Vulnerability Tsx async abort:      Not affected
Flags:                              fpu vme de pse tsc msr pae mce cx8 apic sep mtrr pge mca cmov pat pse36 clflush dts acpi mmx fxsr sse sse2 ss ht tm pbe syscall nx pdpe1gb rdtscp lm constant_tsc arch_perfmon pebs bts rep_good nopl xtopology nonstop_tsc cpuid aperfmperf pni pclmulqdq dtes64 monitor ds_cpl vmx smx est tm2 ssse3 cx16 xtpr pdcm pcid dca sse4_1 sse4_2 x2apic popcnt tsc_deadline_timer aes xsave avx f16c rdrand lahf_lm cpuid_fault epb pti intel_ppin ssbd ibrs ibpb stibp tpr_shadow vnmi flexpriority ept vpid fsgsbase smep erms xsaveopt dtherm arat pln pts md_clear flush_l1d
```

## Campanhas

| Flag | Início (environment.txt) |
|---|---|
| `-O0` | 2026-10-28T09:05:03-03:00 |
| `-O1` | 2026-10-20T16:16:24-03:00 |
| `-O2` | 2026-10-21T14:35:33-03:00 |
| `-O3` | 2026-10-22T12:22:52-03:00 |
| `-Os` | 2026-10-23T01:05:47-03:00 |
