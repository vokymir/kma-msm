= diskuse v bodu 2
Lineární vs. monotónní závislost. Pearsonův koeficient měří, jak těsně body leží kolem přímky. Spearmanův a Kendallův pracují s pořadím, a zachytí tak i nelineární monotónní závislost. Kendallův koeficient má jinou škálu a obvykle vychází v absolutní hodnotě menší.

Alkohol a hustota. Pearson = [ ], Spearman = [ ]. Vztah je záporný: víno s vyšším obsahem alkoholu má zpravidla nižší hustotu. Rozdíl koeficientů je [malý/velký].

Odlehlá pozorování. Po odstranění extrémních hodnot se Pearsonův koeficient změnil o [ ], Spearmanův o [ ]. [Pearsonův koeficient je na extrémy citlivější.]

Souvislost s kvalitou. Nejsilněji s hodnocením souvisí [ ], [ ] a [ ]. Jde o souvislost, nikoli důkaz příčinného vlivu.

= k bodu 3
Párová korelace mezi [ ] a kvalitou je [ ], parciální však [ ]. Párový vztah tedy z velké části [zprostředkovávají / zakrývají] ostatní proměnné, zejména [ ]. Geometricky: po odečtení toho, co z obou proměnných vysvětlí ostatní, svírají zbytky jiný úhel než původní vektory.

= k bodu 5
Model vysvětluje [ ] % variability kvality (upravené R² = [ ]). Významné jsou zejména [ ]. Zvýšení [proměnné] o jednu směrodatnou odchylku odpovídá při pevných ostatních proměnných změně kvality o [ ] bodu. Diagnostika ukazuje [ ], proto [ ]. Kvalita je ordinální veličina, lineární model je tedy pouze přiblížením.

= k bodu 6
Multikolinearitu jsme posoudili pomocí VIF a čísla podmíněnosti. Nejvyšší VIF má [ ] ([ ]), jeho směrodatná chyba je tedy asi [√VIF]krát větší než u nekorelovaných regresorů. Číslo podmíněnosti je [ ]. To odpovídá silným párovým i parciálním korelacím mezi [ ] (body 2 a 3). Odhady zůstávají nestranné, ale mají velký rozptyl a mohou měnit znaménko; predikce tím trpí mnohem méně. Po vyřazení [ ] se směrodatné chyby [ ] a upravené R² se změnilo z [ ] na [ ].

= k bodu 7
Proměnné jsme vybírali krokovou regresí (AIC, BIC) a metodou lasso, doplnili jsme hřebenovou regresi. Parametr penalizace jsme volili 10násobnou křížovou validací na trénovacích datech (75 %). Model [ ] používá [ ] z 11 proměnných a na testovacích datech má RMSE [ ] oproti [ ] u plného modelu. Jako výsledný volíme [ ], protože [ ].
