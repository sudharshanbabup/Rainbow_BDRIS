# waits for the running main workers, then: capacitor-only baseline, secondary studies, one-symbol tails (two processes)
while pgrep -f "python3 main_v11.py" >/dev/null; do sleep 5; done
R=../results
( python3 main_v11.py >> $R/v11_main_2.log 2>&1; python3 queue2_v11.py maps lossy_eval quant blocks >> $R/v11_q2a.log 2>&1 ) &
( python3 queue2_v11.py mech ngsens >> $R/v11_q2b.log 2>&1; python3 main_v11.py >> $R/v11_main_3.log 2>&1
  python3 tail_v11.py v11/prop32_e0.5.pt - circuit prop 200 qpsk >> $R/v11_tail.log 2>&1
  python3 tail_v11.py v11/prop32_e0.5.pt - circuit prop 200 gauss >> $R/v11_tail.log 2>&1
  python3 tail_v11.py v11/flat_e0.5.pt - flat flat 200 qpsk >> $R/v11_tail.log 2>&1 ) &
wait; echo CHAIN DONE >> $R/v11_tail.log
