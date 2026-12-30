// ------------------------------ SETTINGS ------------------------------------

#let logo-path   = "graphics/fav_logo/FAV_cmyk.pdf" // use none to hide it
#let logo-height = 4.2cm

#let poster-title  = "Korelace a regrese kvality bílého vína"
#let poster-author = "Jakub Vokoun"
#let poster-affil  = "Fakulta aplikovaných věd Západočeské univerzity"
#let poster-date   = "30.12.2026"

// A2 = 14pt, A1 = 20pt, A0 = 28pt
#let paper     = "a2"
#let base-size = 13pt

#let accent = rgb(201,151,0)
#let ink    = rgb("#111111")

// Fonts (first one found is used).
#let sans       = ("Arial", "Helvetica", "Liberation Sans", "DejaVu Sans")
#let body-font  = sans
#let head-font  = sans

// Spacing
#let col-gutter = 1.6cm
#let title-size = 2.6em

// --------------------------- TEMPLATE (don't touch) -------------------------

#set page(paper: paper, margin: (x: 1.8cm, top: 1.5cm, bottom: 1.5cm))
#set text(font: body-font, size: base-size, fill: ink, lang: "cs")
#set par(justify: true, leading: 0.60em, spacing: 0.85em)

#show math.equation: set text(font: "New Computer Modern Math")
#show math.equation.where(block: true): set text(size: 1.1em)
#set math.equation(numbering: "(1)")
#show math.equation.where(block: true): set block(above: 1.1em, below: 1.1em)

#show heading.where(level: 1): it => block(
  width: 100%,
  fill: accent,
  inset: (x: 0.6em, y: 0.45em),
  above: 1.0em,
  below: 0.65em,
  align(center, text(font: head-font, fill: white, weight: "bold", size: 1.3em, it.body)),
)
#show heading.where(level: 2): it => block(
  above: 0.9em,
  below: 0.5em,
  text(font: head-font, weight: "bold", fill: accent.darken(25%), size: 1.1em, it.body),
)

#set figure(gap: 0.5em)
#show figure: set block(above: 0.45em, below: 0.45em)
#show figure.caption: set text(font: head-font, size: 0.8em, weight: "bold")

#let fake-smallcaps(s, ratio: 0.78) = s.split(" ").map(w => {
  if w == "" { return "" }
  let first = w.clusters().first()
  text(upper(first)) + text(size: ratio * 1em, upper(w.slice(first.len())))
}).join(" ")

#let poster-header() = {
  set par(justify: false)
  grid(
    columns: (1fr, auto),
    column-gutter: 2em,
    align: (left + horizon, right + horizon),
    {
      text(font: head-font, size: title-size, weight: "bold", fake-smallcaps(poster-title))
      v(0.5em)
      text(size: 1.7em)[#poster-author#super[1]]
      linebreak()
      text(size: 1.15em)[#super[1]#poster-affil]
      linebreak()
      v(0.9em)
      text()[#poster-date]
    },
    if logo-path != none { image(logo-path, height: logo-height) },
  )
  line(length: 100%, stroke: 0.16em + ink)
  v(0.4em)
}

// Tabulka s jemnějším vzhledem
#let nice-table(..args) = {
  set text(size: 0.82em)
  table(
    stroke: (x, y) => if y == 0 { (bottom: 0.1em + ink) } else { (bottom: 0.03em + luma(190)) },
    inset: (x: 0.5em, y: 0.22em),
    align: (left, center, center, center, center, center),
    ..args,
  )
}

// -------------------------------- START HERE ---------------------------------

#poster-header()

#columns(2, gutter: col-gutter)[

  = Úvod

  - *Data:* Wine Quality (UCI 186), bílé víno, $n = 4898$; 11 spojitých
    fyzikálně-chemických veličin a ordinální *quality* ($3$–$9$) jako přirozená
    vysvětlovaná proměnná (hodnocení, jež predikujeme z měření).#footnote([Při práci
    byla použita umělá inteligence pro konzultaci postupu a pomoc s vizualizacemi;
    volbu metod, kontrolu a interpretaci provedl autor.])
  - *Nástroje:* `Python` (`scipy`, `statsmodels`, `scikit-learn`, `seaborn`,
    `networkx`); $alpha = 0.05$, vícenásobné testy Holmovou korekcí.

  = Párové míry závislosti

  - *Koeficienty:* Pearson měří *lineární* závislost, Spearman a Kendall vycházejí
    z *pořadí* (zachytí i nelineární monotónní vztah); Kendall má jinou škálu,
    proto v $|r|$ obvykle vychází menší. Holm: $53$ z $66$ dvojic (Pearson),
    $51$ z $66$ (Spearman), $50$ z $66$ (Kendall).
  - *Alkohol – hustota:* Pearson $-0.780$, Spearman $-0.822$ (Kendall $-0.635$):
    více alkoholu $=>$ nižší hustota; rozdíl koeficientů je jen $0.042$.
    *Fisherovy 95% IS:* alkohol–kvalita $(0.413; 0.458)$, hustota–alkohol
    $(-0.791; -0.769)$, hustota–zbytk. cukr $(0.830; 0.847)$.
  - *Odlehlá pozorování:* po vyřazení hodnot nad 99. percentilem obou proměnných
    (90 řádků) se Pearson změnil o $0.021$ ($-0.780 -> -0.801$), Spearman o $0.006$;
    pro cukr–hustotu (77 řádků) o $0.017$, resp. $0.010$. *Pearson je na extrémy citlivější.*
  - *S kvalitou* nejsilněji souvisí *alkohol* ($0.436$), *hustota* ($-0.307$) a
    *chloridy* ($-0.210$; Spearman $-0.314$). Jde o souvislost, ne příčinnost.

  #nice-table(
    columns: (1.7fr, 1fr, 1fr, 1fr),
    [*Dvojice*], [*Pearson*], [*Spearman*], [*Kendall*],
    [alkohol – kvalita], [$0.436$], [$0.440$], [$0.347$],
    [hustota – kvalita], [$-0.307$], [$-0.348$], [$-0.267$],
    [chloridy – kvalita], [$-0.210$], [$-0.314$], [$-0.245$],
    [zbytk. cukr – hustota], [$0.839$], [$0.780$], [$0.589$],
    [alkohol – hustota], [$-0.780$], [$-0.822$], [$-0.635$],
  )

  #figure(
    image("correlations.png", width: 100%),
    caption: [Korelační matice: Pearson, Spearman, Kendall],
  )

  = Parciální korelace

  - *Zdánlivá závislost:* alkohol – kvalita $0.436 -> 0.114$
    (Holm $p = 6.1 times 10^(-14)$): párový vztah z velké části
    *zprostředkovávají* hustota a zbytkový cukr, které s alkoholem silně souvisí.
  - *Skrytá závislost:* zbytkový cukr – kvalita $-0.098 -> +0.153$ (obrat znaménka);
    cukr – alkohol $-0.451 -> +0.749$ (největší změna $1.20$).
  - Geometricky: po odečtení toho, co z obou proměnných vysvětlí ostatní,
    svírají zbytky jiný úhel než původní vektory.

  #figure(
    image("partial_heatmaps.png", width: 100%),
    caption: [Párová (Pearson) a parciální korelace; změny a obraty znamének],
  )

  = Multikolinearita

  - *VIF:* *hustota* $28.23$ (směrodatná chyba $times 5.31$), cukr $12.64$, alkohol $7.71$;
    *číslo podmíněnosti* korelační matice $12.49$ (nejmenší vlastní číslo $0.021$).
  - Vazby z bodů 2 a 3: hustota–cukr $0.84 -> 0.94$, hustota–alkohol
    $-0.78 -> -0.86$. Odhady jsou nestranné, ale s velkým rozptylem a možným
    obratem znaménka; predikce tím trpí méně.
  - Bez *hustoty* se směrodatné chyby zmenšily: cukr $0.0075 -> 0.0026$,
    alkohol $0.0242 -> 0.0113$ (viz též upravené $R^2$ v regresi).

  #figure(
    image("multicollinearity.png", width: 100%),
    caption: [Korelační matice regresorů a VIF (čárkovaně hranice 5 a 10)],
  )

  #colbreak()

  = Vícerozměrný regresní model

  $R^2 = 0.282$, upravené $R^2 = 0.280$, $F(11, 4886) = 174.3$ ($p < 10^(-15)$).
  Vybrané významné prediktory (odhad a 95% IS, $p$, efekt změny o 1 SD):

  #nice-table(
    columns: (1.4fr, 1.9fr, 0.7fr, 0.7fr),
    [*Prediktor*], [*Odhad (95% IS)*], [*$1$ SD*], [*$p$*],
    [prchavá kyselost], [-1.863 (−2.086; −1.640)], [$-0.188$], [$< 10^(-50)$],
    [zbytkový cukr], [+0.0815 (0.0667; 0.0962)], [$+0.413$], [$< 10^(-25)$],
    [hustota], [−150.3 (−187.7; −112.9)], [$-0.449$], [$< 10^(-14)$],
    [alkohol], [+0.193 (0.146; 0.241)], [$+0.238$], [$< 10^(-14)$],
    [$"pH"$], [+0.686 (0.480; 0.893)], [$+0.104$], [$< 10^(-10)$],
    [sírany], [+0.631 (0.435; 0.828)], [$+0.072$], [$< 10^(-9)$],
  )

  #text(size: 0.75em)[_Efekt 1 SD = změna kvality o 1 směrodatnou odchylku prediktoru
  při pevných ostatních: zbytkový cukr +0.413, hustota −0.449, alkohol +0.238 bodu._]

  *Diagnostika:* Jarque–Bera $p = 2.3 times 10^(-55)$ (šikmost $0.073$, špičatost
  $4.10$), Breusch–Pagan $p = 2.8 times 10^(-15)$, RESET $p = 0.018$, $243$ bodů
  nad $4 / n$ (max. Cook $1.04$) $=>$ robustní (HC3) chyby. Bez *hustoty* se upravené
  $R^2$ změní z $0.2803$ na $0.2713$; kvalita je ordinální, lineární model je jen
  přiblížení.

  #figure(
    image("regression_diagnostics.png", width: 100%),
    caption: [Rezidua vs. vyrovnané hodnoty, Q–Q graf, leverage a Cookova vzdálenost],
  )

  = Výběr proměnných a srovnání modelů

  Kroková regrese (AIC, BIC), lasso a ridge; parametr z $10$násobné křížové
  validace (trénovací $75 %$, $2970$ řádků; testovací $991$). *Stepwise BIC* má $8$ z $11$
  proměnných, RMSE $0.765$ oproti $0.764$ u plného modelu.

  #nice-table(
    columns: (1.4fr, 0.6fr, 0.9fr, 1fr, 1fr, 0.9fr),
    [*Model*], [*Prom.*], [*$R^2_"adj"$*], [*AIC*], [*BIC*], [*RMSE*],
    [plný OLS], [11], [$0.2969$], [$-1757.8$], [$-1685.8$], [$0.7645$],
    [stepwise AIC], [9], [$0.2970$], [$-1760.0$], [$-1700.0$], [$0.7655$],
    [stepwise BIC], [8], [$0.2961$], [$-1757.4$], [$-1703.4$], [$0.7652$],
    [lasso CV], [11], [$0.2969$], [$-1757.8$], [$-1685.8$], [$0.7643$],
    [lasso 1-SE], [7], [$0.2625$], [$-1620.0$], [$-1572.0$], [$0.7733$],
    [ridge CV], [11], [$0.2969$], [$-1757.8$], [$-1686.0$], [$0.7643$],
  )

  *Volíme ridge CV* (RMSE $0.7643$, stabilizace při multikolinearitě);
  alternativou je *stepwise BIC* ($8$ proměnných, BIC $-1703.4$), lasso 1-SE
  ($7$ proměnných) má RMSE $0.7733$.

  #figure(
    image("cv_error.png", width: 100%),
    caption: [Chyba 10násobné křížové validace: lasso ($alpha = 0.0001$), ridge ($alpha = 0.63$)],
  )

  = Závěr

  - Alkohol–kvalita klesá z $0.436$ na $0.114$ po kontrole ostatních; nejužší
    vazby tvoří hustota, cukr a alkohol (VIF až $28.2$).
  - Regularizace (ridge) i redukce (BIC) dávají RMSE $0.764$–$0.765$; model
    vysvětluje jen $28 %$ a porušuje předpoklady (popisný, ne kauzální závěr).

]
