#!/bin/bash
# verdict_77.sh —— 十行判决 + 方向计数（纯读, 秒级）
cd ~/libero-il-lab || exit 1
printf "%-4s %-4s %-9s %-9s %-8s %-6s\n" CLI 注 A n10 Δpp 方向
W=0; L=0; TIE=0; N=0; SUM=0
for T in 0 1 2 3 4 5 6 7 8 9; do
  A=$(grep -oE 'Success rate [0-9.]+' "ours_protocolA_task${T}.log" 2>/dev/null | grep -oE '[0-9.]+$' | tail -1)
  B=$(grep -oE 'Success rate [0-9.]+' "n10_task${T}.log" 2>/dev/null | grep -oE '[0-9.]+$' | tail -1)
  case "$T" in 1|8) NOTE="锚";; *) NOTE="";; esac
  if [ -z "$A" ] || [ -z "$B" ]; then
    printf "%-4s %-4s %-9s %-9s %-8s %-6s\n" "$T" "$NOTE" "${A:-缺}%" "${B:-缺}%" "—" "待审"; continue
  fi
  read -r D DIR < <(python -c "a,b=$A,$B; d=b-a; print(f'{d:+.1f}', 'n10↑' if d>0 else ('n10↓' if d<0 else '平'))")
  case "$DIR" in n10↑) W=$((W+1));; n10↓) L=$((L+1));; *) TIE=$((TIE+1));; esac
  N=$((N+1)); SUM=$(python -c "print(f'{$SUM+$D:.1f}')")
  printf "%-4s %-4s %-9s %-9s %-8s %-6s\n" "$T" "$NOTE" "${A}%" "${B}%" "$D" "$DIR"
done
echo "—— 方向计数: n10↑ $W / n10↓ $L / 平 $TIE  (已判 $N/10 行) ——"
[ "$N" -gt 0 ] && python -c "print(f'—— 平均 Δ = {$SUM/$N:+.2f} pp ——')"
