from __future__ import annotations

import re
from typing import Any, cast

import numpy as np
import pandas as pd


CLASSIFICATION = "classification"
REGRESSION = "regression"


def _parameter(name: str, controls: str, interpretation: str) -> dict[str, str]:
    return {"name": name, "controls": controls, "interpretation": interpretation}


MODEL_GUIDES: dict[str, dict[str, Any]] = {
    "logistic_regression": {
        "task": CLASSIFICATION, "name": "Logistinen regressio",
        "definition": "Lineaarinen luokitin, joka mallintaa luokan todennäköisyyttä logistisella funktiolla.",
        "advantages": "Nopea lähtötaso, usein hyvin tulkittavat kertoimet ja todennäköisyysarviot; regularisointi hillitsee suuria kertoimia.",
        "limitations": "Päätösraja on lineaarinen muunnetussa piirreavaruudessa; epälineaariset yhteydet ja piirteiden mittakaava vaativat huomiota.",
        "use_cases": "Lineaarinen vertailutaso, kohtuullinen piirrejoukko, tulkittavuuden tarve.",
        "tradeoffs": "Vaatii yleensä numeeristen piirteiden skaalausta. C:n pienentäminen vahvistaa regularisointia; suuri C voi lisätä ylisovittamista.",
        "cost": "Matala–keskitaso", "interpretability": "Keskitaso",
        "hyperparameters": [
            _parameter("C", "Käänteinen regularisoinnin voimakkuus", "Pienempi C kutistaa kertoimia enemmän; liian suuri C voi ylisovittaa."),
            _parameter("penalty", "L1 tai L2", "L1 voi tuottaa nollakertoimia; L2 kutistaa kertoimia yleensä tasaisesti."),
            _parameter("class_weight", "Ei painotusta tai tasapainotettu", "Tasapainotus lisää harvinaisten luokkien vaikutusta, mutta ei korvaa tarkoitukseen sopivaa metriikkaa."),
            _parameter("max_iter", "Optimoinnin enimmäiskierrokset", "Suurempi arvo voi auttaa konvergenssissa, mutta kasvattaa laskentaa."),
        ],
        "common_mistakes": "Kertoimien tulkinta ilman skaalausta, konvergenssivaroitusten sivuuttaminen tai accuracy-metriikkaan luottaminen epätasapainossa.",
    },
    "decision_tree_classifier": {
        "task": CLASSIFICATION, "name": "Päätöspuu (luokittelu)",
        "definition": "Ehdollisten sääntöjen puu, joka jakaa piirreavaruutta luokkia erotteleviin osiin.",
        "advantages": "Käsittelee epälineaarisia rajoja ja on mahdollista kuvata päätössääntöinä; numeerista skaalausta ei yleensä tarvita.",
        "limitations": "Syvä puu voi oppia koulutusrivit lähes sellaisenaan ja olla epävakaa pienille muutoksille.",
        "use_cases": "Sääntöpohjaisen tulkinnan tarve, epälineaariset suhteet ja pienet/kohtuulliset taulukot.",
        "tradeoffs": "max_depth ja min_samples_leaf rajoittavat monimutkaisuutta; pienempi puu voi yleistää paremmin mutta jättää rakenteita oppimatta.",
        "cost": "Matala", "interpretability": "Korkea, jos puu on pieni",
        "hyperparameters": [
            _parameter("max_depth", "Suurin puusyvyys", "Kasvattaminen mahdollistaa yksityiskohtaisemmat säännöt ja kasvattaa ylisovittamisen riskiä."),
            _parameter("min_samples_split", "Solmun jakamiseen tarvittavat rivit", "Suurempi arvo rajoittaa haarautumista ja voi lisätä harhaa."),
            _parameter("min_samples_leaf", "Lehden vähimmäisrivimäärä", "Suurempi arvo tasoittaa päätöksiä ja vähentää yksittäisten rivien vaikutusta."),
            _parameter("criterion", "Jaon laatukriteeri", "Gini ja entropia mittaavat luokkien sekoittumista eri tavoin; kumpikaan ei ole yleisesti paras."),
        ],
        "common_mistakes": "Rajoittamattoman puun valitseminen vain koulutustuloksen perusteella.",
    },
    "random_forest_classifier": {
        "task": CLASSIFICATION, "name": "Satunnaismetsä (luokittelu)",
        "definition": "Bagging-ensemble, joka yhdistää bootstrap-otoksilla ja satunnaisilla piirrejoukoilla opittuja päätöspuita.",
        "advantages": "Mallintaa epälineaarisuuksia ja vuorovaikutuksia; puiden yhdistäminen vähentää yksittäisen puun varianssia.",
        "limitations": "Useita puita on vaikeampi tulkita kuin yhtä pientä puuta; malli voi olla muistiltaan ja ennusteeltaan raskaampi.",
        "use_cases": "Monipuolinen epälineaarinen vertailumalli taulukkomuotoiselle datalle.",
        "tradeoffs": "Skaalausta ei tavallisesti tarvita. Tasapainotus ja luokkakohtaiset mittarit on arvioitava erikseen; tärkeys ei osoita syy-yhteyttä.",
        "cost": "Keskitaso–korkea", "interpretability": "Matala–keskitaso",
        "hyperparameters": [
            _parameter("n_estimators", "Puiden määrä", "Lisäpuut voivat vakauttaa arviota mutta kasvattavat laskentaa; hyöty tasaantuu."),
            _parameter("max_depth", "Puiden enimmäissyvyys", "Syvemmät puut oppivat monimutkaisuutta ja voivat ylisovittaa."),
            _parameter("min_samples_leaf", "Lehden vähimmäisrivimäärä", "Suurempi arvo tasoittaa yksittäisten puiden ennusteita."),
            _parameter("max_features", "Kussakin jaossa tutkittava piirreosuus", "Pienempi osuus lisää puiden erilaisuutta mutta voi kasvattaa harhaa."),
        ],
        "common_mistakes": "Oletus, että puupohjainen malli poistaa datan vuoto- tai ryhmäjaon riskit.",
    },
    "gradient_boosting_classifier": {
        "task": CLASSIFICATION, "name": "Gradient boosting (luokittelu)",
        "definition": "Peräkkäin opittujen heikkojen puiden ensemble, jossa seuraavat puut korjaavat aiemman mallin virheitä.",
        "advantages": "Joustava epälineaarinen mallinnus ja useita säädettäviä monimutkaisuuden säätimiä.",
        "limitations": "Peräkkäinen koulutus on hitaampaa kuin puiden bagging; suuri kapasiteetti ja pitkä koulutus voivat ylisovittaa.",
        "use_cases": "Taulukkomuotoisen datan epälineaarinen ehdokas, kun huolellinen validointi on käytettävissä.",
        "tradeoffs": "Pienempi learning_rate tarvitsee usein enemmän estimaattoreita; syvyys ja näyteosuus ohjaavat monimutkaisuutta.",
        "cost": "Keskitaso–korkea", "interpretability": "Matala",
        "hyperparameters": [
            _parameter("n_estimators", "Boosting-vaiheiden määrä", "Lisävaiheet voivat parantaa sovitusta, mutta kasvattavat laskentaa ja ylisovittamisen riskiä."),
            _parameter("learning_rate", "Kunkin vaiheen vaikutuksen voimakkuus", "Pienempi arvo oppii hitaammin ja voi vaatia enemmän vaiheita."),
            _parameter("max_depth", "Yksittäisen peruspuun syvyys", "Syvemmät peruspuut mallintavat vuorovaikutuksia, mutta lisäävät monimutkaisuutta."),
            _parameter("subsample", "Kunkin vaiheen käytettävä koulutusosuus", "Alle 1:n arvo voi vähentää varianssia; se lisää stokastisuutta."),
        ],
        "common_mistakes": "Mallin säätäminen lopullisella testijoukolla tai useiden voimakkaiden asetusten hakeminen ilman CV-budjettia.",
    },
    "hist_gradient_boosting_classifier": {
        "task": CLASSIFICATION, "name": "HistGradientBoosting (luokittelu)",
        "definition": "Histogrammipohjainen gradient boosting, joka ryhmittelee jatkuvia arvoja ennen puujakoja.",
        "advantages": "Voi olla tehokas suuremmissa taulukoissa ja mallintaa epälineaarisuuksia.",
        "limitations": "Tiheä one-hot-esikäsittely voi käyttää paljon muistia; yksittäisiä päätöksiä ei ole helppo tulkita.",
        "use_cases": "Suurempi aineisto, kun muistiraja ja koodattujen piirteiden määrä on arvioitu.",
        "tradeoffs": "Learning rate, max_iter ja lehtisolmujen koko säätelevät kustannusta ja monimutkaisuutta; skaalausta ei tavallisesti tarvita.",
        "cost": "Keskitaso–korkea", "interpretability": "Matala",
        "hyperparameters": [
            _parameter("max_iter", "Boosting-vaiheiden määrä", "Suurempi arvo pidentää koulutusta ja voi ylisovittaa."),
            _parameter("learning_rate", "Kunkin vaiheen vaikutus", "Pienempi arvo oppii hitaammin ja voi vaatia enemmän vaiheita."),
            _parameter("max_leaf_nodes", "Yksittäisen puun suurin lehtimäärä", "Suurempi arvo kasvattaa kunkin vaiheen kapasiteettia."),
            _parameter("min_samples_leaf", "Lehden vähimmäisrivimäärä", "Suurempi arvo tasoittaa puuta ja voi vähentää varianssia."),
        ],
        "common_mistakes": "Tiheän one-hot-matriisin muistijäljen unohtaminen ennen koulutusta.",
    },
    "support_vector_classifier": {
        "task": CLASSIFICATION, "name": "Tukivektorikone (SVM)",
        "definition": "Etsii luokkia erottavaa marginaalia; kernel voi mallintaa epälineaarista päätösrajaa.",
        "advantages": "Tehokas joissakin pienissä tai keskisuurissa, korkeaulotteisissa aineistoissa.",
        "limitations": "Skaalaus on tärkeää; kernel- ja suuret rivimäärät voivat kasvattaa laskentaa; todennäköisyydet eivät ole oletusarvoisesti käytettävissä.",
        "use_cases": "Skaalattu pienempi/keskikokoinen aineisto, kun marginaaliperusteinen vertailu on hyödyllinen.",
        "tradeoffs": "C ja kernel-parametri ohjaavat marginaalia ja monimutkaisuutta; ennustus voi olla kallis suurella tukivektorimäärällä.",
        "cost": "Keskitaso–korkea", "interpretability": "Matala",
        "hyperparameters": [
            _parameter("C", "Virheiden ja marginaalin välinen kompromissi", "Suurempi C pyrkii sovittamaan koulutusdataa tarkemmin ja voi ylisovittaa."),
            _parameter("kernel", "Lineaarinen tai RBF-ydin", "RBF sallii epälineaarisuuden mutta lisää viritys- ja laskentatarvetta."),
            _parameter("gamma", "RBF-ytimen vaikutussäde", "Suuri gamma tekee päätösrajasta paikallisemman ja voi ylisovittaa."),
            _parameter("class_weight", "Luokkien painotus", "Tasapainotus muuttaa virheiden kustannusta; arvioi recall/precision luokittain."),
        ],
        "common_mistakes": "Skaalaamattomien piirteiden käyttö tai hyvin suuren aineiston RBF-viritys.",
    },
    "k_nearest_neighbors_classifier": {
        "task": CLASSIFICATION, "name": "K lähintä naapuria (luokittelu)",
        "definition": "Ennustaa lähimpien koulutushavaintojen luokkien perusteella.",
        "advantages": "Yksinkertainen ja joustava epälineaarinen vertailumalli ilman erillistä parametrien sovitusta.",
        "limitations": "Etäisyydet kärsivät mittakaavaeroista ja suurista dimensioista; ennustus ja muistinkäyttö kasvavat aineiston mukana.",
        "use_cases": "Pienempi, hyvin skaalattu aineisto, jossa paikalliset naapurit ovat merkityksellisiä.",
        "tradeoffs": "Pienempi n_neighbors reagoi paikallisiin rakenteisiin ja kohinaan; suurempi tasoittaa mutta voi lisätä harhaa.",
        "cost": "Sovitus matala, ennustus kasvaa aineiston mukana", "interpretability": "Matala–keskitaso",
        "hyperparameters": [
            _parameter("n_neighbors", "Naapurien määrä", "Pieni arvo on joustava ja herkkä kohinalle; suuri arvo tasoittaa rajaa."),
            _parameter("weights", "Tasapainotettu tai yhtäläinen naapuriäänestys", "Etäisyyspainotus korostaa läheisiä pisteitä."),
            _parameter("p", "Minkowski-etäisyyden aste", "p=1 vastaa Manhattan-etäisyyttä ja p=2 euklidista etäisyyttä."),
        ],
        "common_mistakes": "Skaalauksen unohtaminen, kategoristen koodien pitäminen keinotekoisena järjestyksenä tai suuren datasetin käyttö ilman kustannusarviota.",
    },
    "gaussian_naive_bayes": {
        "task": CLASSIFICATION, "name": "Gaussian Naive Bayes",
        "definition": "Bayes-luokitin, joka olettaa numeeristen piirteiden ehdolliset jakaumat normaalisiksi ja piirteet ehdollisesti riippumattomiksi.",
        "advantages": "Nopea, kevyt lähtötaso ja usein käyttökelpoinen pienessä aineistossa.",
        "limitations": "Piirteiden riippumattomuusoletus on usein epätosi; one-hot-piirteet ja jatkuvien jakaumien oletus voivat olla huono yhdistelmä.",
        "use_cases": "Nopea vertailutaso, erityisesti kun riippumattomuusoletus on kohtuullinen.",
        "tradeoffs": "Skaalaus ei yleensä ratkaise riippumattomuusoletusta. Luokka-priorit ja varianssin tasoitus vaikuttavat tuloksiin.",
        "cost": "Matala", "interpretability": "Keskitaso",
        "hyperparameters": [
            _parameter("var_smoothing", "Varianssien suhteellinen tasoitus", "Suurempi arvo vakauttaa lähes vakioita piirteitä mutta muuttaa jakaumamallia."),
            _parameter("priors", "Luokkien ennakkotodennäköisyydet", "Aineistosta arvioidut tai käyttäjän tuntemukseen perustuvat priorien painot."),
        ],
        "common_mistakes": "Riippumattomuusoletuksen käsittäminen todeksi tai mallin valitseminen accuracy-arvon perusteella.",
    },
    "linear_regression": {
        "task": REGRESSION, "name": "Lineaarinen regressio",
        "definition": "Sovittaa piirteiden lineaarisen yhdistelmän jatkuvan kohteen ennustamiseen.",
        "advantages": "Nopea lähtötaso; kertoimet voivat kuvata ehdollisia lineaarisia yhteyksiä mallin oletuksilla.",
        "limitations": "Herkkyys poikkeaville arvoille ja multikollineaarisuudelle; lineaarisuus- ja virheoletukset on arvioitava.",
        "use_cases": "Lineaarinen vertailutaso ja kertoimien tarkastelu.",
        "tradeoffs": "Vahvat poikkeamat voivat vaikuttaa sovitukseen. Skaalaus helpottaa kertoimien vertailua mutta ei korjaa väärää mallimuotoa.",
        "cost": "Matala", "interpretability": "Keskitaso–korkea",
        "hyperparameters": [], "common_mistakes": "R²:n tulkitseminen syy-yhteydeksi tai jäännösten rakenteen sivuuttaminen.",
    },
    "ridge_regression": {
        "task": REGRESSION, "name": "Ridge-regressio",
        "definition": "Lineaarinen regressio L2-rangaistuksella, joka kutistaa kertoimia kohti nollaa.",
        "advantages": "Voi vakauttaa kertoimia korreloituneilla piirteillä ja vähentää varianssia.",
        "limitations": "Kertoimet eivät yleensä putoa täsmälleen nollaan; skaalaus vaikuttaa rangaistukseen.",
        "use_cases": "Lineaariset suhteet, multikollineaarisuus tai useita piirteitä suhteessa havaintoihin.",
        "tradeoffs": "Alpha kasvattaa kutistusta; liian suuri alpha lisää alisovittamisen riskiä.",
        "cost": "Matala", "interpretability": "Keskitaso",
        "hyperparameters": [_parameter("alpha", "L2-rangaistuksen voimakkuus", "Suurempi alpha kutistaa kertoimia enemmän; skaalaus on tärkeä."),
                            _parameter("fit_intercept", "Vakiotermin sovitus", "Poista vain, jos nollataso on perusteltu aineiston määrittelyssä.")],
        "common_mistakes": "Alpha-arvon arviointi eri mittakaavan piirteillä ilman skaalausta.",
    },
    "lasso_regression": {
        "task": REGRESSION, "name": "Lasso-regressio",
        "definition": "Lineaarinen regressio L1-rangaistuksella, joka voi asettaa osan kertoimista täsmälleen nollaan.",
        "advantages": "Tuottaa harvan kertoimiston ja voi toimia piirrevalinnan lähtökohtana.",
        "limitations": "Korreloiduista piirteistä voi valita epävakaasti; skaalaus ja alpha vaikuttavat voimakkaasti.",
        "use_cases": "Lineaarinen malli, jossa harva kertoimisto on hyödyllinen.",
        "tradeoffs": "Suurempi alpha lisää nollakertoimia ja voi lisätä harhaa; valitse CV:llä.",
        "cost": "Matala–keskitaso", "interpretability": "Keskitaso",
        "hyperparameters": [_parameter("alpha", "L1-rangaistuksen voimakkuus", "Suurempi alpha kasvattaa kutistusta ja voi nollata useampia kertoimia."),
                            _parameter("max_iter", "Optimoinnin enimmäiskierrokset", "Suurempi arvo voi ratkaista konvergenssiongelmia mutta kasvattaa laskentaa.")],
        "common_mistakes": "Nollakertoimien pitäminen varmana todisteena piirteen merkityksettömyydestä.",
    },
    "decision_tree_regressor": {
        "task": REGRESSION, "name": "Päätöspuu (regressio)",
        "definition": "Jakaa piirreavaruuden sääntöihin ja ennustaa kunkin lehden kohdearvojen perusteella.",
        "advantages": "Mallintaa epälineaarisia suhteita ja on visualisoitavissa, jos puu rajataan.",
        "limitations": "Syvä puu ylisovittaa helposti ja voi olla epävakaa; skaalausta ei yleensä tarvita.",
        "use_cases": "Epälineaariset säännöt ja tulkittavan pienen puun vertailu.",
        "tradeoffs": "Syvyys ja lehden minimikoko säätelevät bias-variance-kompromissia.",
        "cost": "Matala", "interpretability": "Korkea, jos puu on pieni",
        "hyperparameters": [_parameter("max_depth", "Suurin puusyvyys", "Suurempi syvyys lisää joustavuutta ja ylisovittamisen vaaraa."),
                            _parameter("min_samples_leaf", "Lehden vähimmäisrivimäärä", "Suurempi arvo tasoittaa ennustetta."),
                            _parameter("criterion", "Virheen mitta", "Squared error, absolute error ja poisson vastaavat erilaisiin tavoitejakaumiin.")],
        "common_mistakes": "Syvän puun valitseminen vain koulutusvirheen perusteella.",
    },
    "random_forest_regressor": {
        "task": REGRESSION, "name": "Satunnaismetsä (regressio)",
        "definition": "Yhdistää satunnaistetuilla otoksilla opittujen regressiopuiden ennusteita.",
        "advantages": "Mallintaa epälineaarisuuksia ja vähentää yksittäisen puun varianssia.",
        "limitations": "Tulkittavuus heikkenee puiden määrän kasvaessa; laskenta ja muistinkäyttö kasvavat.",
        "use_cases": "Epälineaarinen taulukkomuotoisen datan vertailumalli.",
        "tradeoffs": "Puupohjainen malli ei yleensä tarvitse skaalausta. Äärimmäiset arvot voivat silti vaikuttaa lehtien ennusteisiin.",
        "cost": "Keskitaso–korkea", "interpretability": "Matala–keskitaso",
        "hyperparameters": [_parameter("n_estimators", "Puiden määrä", "Lisää vakautta ja laskentaa; hyöty voi tasaantua."),
                            _parameter("max_depth", "Puiden enimmäissyvyys", "Syvyys lisää mallin kapasiteettia."),
                            _parameter("min_samples_leaf", "Lehden vähimmäisrivimäärä", "Suurempi arvo tasoittaa yksittäisten puiden ennusteita."),
                            _parameter("max_features", "Kussakin jaossa tutkittava piirreosuus", "Pienempi osuus lisää puiden erilaisuutta.")],
        "common_mistakes": "Oletus, että ensemble on automaattisesti kestävä poikkeaville arvoille tai datavuodolle.",
    },
    "gradient_boosting_regressor": {
        "task": REGRESSION, "name": "Gradient boosting (regressio)",
        "definition": "Peräkkäin opittujen puiden kokonaisuus, jossa seuraavat vaiheet sovittavat aiemmin jäljelle jäänyttä virhettä.",
        "advantages": "Joustava epälineaarinen regressio monimutkaisille taulukkosuhteille.",
        "limitations": "Sarjallinen koulutus ja monet vuorovaikuttavat hyperparametrit; ylisovittaminen mahdollista.",
        "use_cases": "Epälineaarinen mallinnus, kun CV ja laskentabudjetti ovat käytettävissä.",
        "tradeoffs": "Learning rate, puiden määrä, syvyys ja subsample säätelevät virheen korjausta ja monimutkaisuutta.",
        "cost": "Keskitaso–korkea", "interpretability": "Matala",
        "hyperparameters": [_parameter("learning_rate", "Vaiheiden vaikutuksen voimakkuus", "Pienempi arvo tarvitsee usein useampia vaiheita."),
                            _parameter("n_estimators", "Boosting-vaiheiden määrä", "Lisävaiheet lisäävät kapasiteettia ja kustannusta."),
                            _parameter("max_depth", "Peruspuun syvyys", "Syvemmät puut mallintavat monimutkaisempia suhteita."),
                            _parameter("subsample", "Kunkin vaiheen koulutusosuus", "Alle 1:n arvo lisää stokastisuutta ja voi vähentää varianssia.")],
        "common_mistakes": "Testijoukon käyttö learning rate- tai estimator-määrän valintaan.",
    },
    "hist_gradient_boosting_regressor": {
        "task": REGRESSION, "name": "HistGradientBoosting (regressio)",
        "definition": "Histogrammipohjainen gradient boosting jatkuvan kohteen ennustamiseen.",
        "advantages": "Voi olla tehokas suuremmissa taulukoissa ja käsitellä epälineaarisuuksia.",
        "limitations": "Tiheän esikäsittelymatriisin muistitarve; malli on vaikeasti tulkittava.",
        "use_cases": "Suurempi aineisto, kun koodauksen muistijälki on arvioitu.",
        "tradeoffs": "max_iter, learning_rate, max_leaf_nodes ja min_samples_leaf säätelevät kompleksisuutta.",
        "cost": "Keskitaso–korkea", "interpretability": "Matala",
        "hyperparameters": [_parameter("max_iter", "Boosting-vaiheiden määrä", "Suurempi arvo kasvattaa kustannusta ja ylisovittamisriskiä."),
                            _parameter("learning_rate", "Vaiheiden vaikutus", "Pienempi arvo oppii hitaammin."),
                            _parameter("max_leaf_nodes", "Puun lehtien enimmäismäärä", "Suurempi arvo kasvattaa perusmallin kapasiteettia."),
                            _parameter("min_samples_leaf", "Lehden vähimmäisrivimäärä", "Suurempi arvo tasoittaa puuta.")],
        "common_mistakes": "Mallin käynnistäminen ilman muistibudjetin tarkistusta.",
    },
}


def _column_family(series: pd.Series) -> str:
    if pd.api.types.is_bool_dtype(series):
        return "categorical"
    if pd.api.types.is_numeric_dtype(series):
        return "numeric"
    if pd.api.types.is_object_dtype(series) or pd.api.types.is_string_dtype(series) or isinstance(series.dtype, pd.CategoricalDtype):
        return "categorical"
    if pd.api.types.is_datetime64_any_dtype(series):
        return "datetime"
    return "unsupported"


def infer_problem_type(target: pd.Series, *, numeric_class_threshold: int = 10) -> dict[str, Any]:
    """Suggest a task from the observed target, while keeping the choice overridable."""
    if not isinstance(target, pd.Series):
        raise TypeError("target must be a pandas Series")
    if numeric_class_threshold < 2:
        raise ValueError("numeric_class_threshold must be at least 2")
    observed = target.dropna()
    if observed.empty:
        raise ValueError("target has no non-missing observations")
    unique_count = int(observed.nunique(dropna=True))
    numeric_values = np.asarray(pd.to_numeric(observed, errors="coerce"), dtype=np.float64)
    integer_like = bool(np.all(np.isclose(numeric_values, np.round(numeric_values))))
    if pd.api.types.is_bool_dtype(target) or not pd.api.types.is_numeric_dtype(target):
        suggested = CLASSIFICATION
        reason = "Kohde on kategorinen tai totuusarvotyyppinen; tarkista, että luokat ovat ennustettavia luokkia."
    elif unique_count <= numeric_class_threshold and (
        pd.api.types.is_integer_dtype(target.dtype)
        or integer_like
    ):
        suggested = CLASSIFICATION
        reason = (
            f"Numeerisessa kohteessa on {unique_count} erillistä arvoa (ehdotusraja {numeric_class_threshold}); "
            "arvot voivat olla luokkakoodeja tai diskreettiä tavoitetta. Valinta on käyttäjän vastuulla."
        )
    else:
        suggested = REGRESSION
        reason = f"Numeerisessa kohteessa havaittiin {unique_count} erillistä arvoa; jatkuva ennuste vaikuttaa mahdolliselta, mutta tarkista yksiköt ja tarkoitus."
    return {
        "suggested": suggested,
        "reason": reason,
        "observed_values": int(len(observed)),
        "unique_values": unique_count,
        "missing_values": int(target.isna().sum()),
        "override_allowed": True,
    }


def _identifier_name(column: Any) -> bool:
    tokens = [token for token in re.split(r"[^a-z0-9]+", str(column).casefold()) if token]
    return bool(set(tokens) & {"id", "key", "uuid", "guid"}) or str(column).casefold().endswith(("id", "key", "code"))


def assess_dataset_suitability(
    frame: pd.DataFrame,
    target: Any,
    feature_columns: list[Any],
    *,
    task: str | None = None,
    high_cardinality_threshold: int = 50,
    imbalance_threshold: float = 0.10,
    identifier_unique_threshold: float = 0.98,
) -> dict[str, Any]:
    """Summarize observed risks; deliberately does not assert ML suitability."""
    if not isinstance(frame, pd.DataFrame):
        raise TypeError("frame must be a pandas DataFrame")
    if not frame.columns.is_unique:
        raise ValueError("dataset assessment requires unique column names")
    if target not in frame.columns:
        raise ValueError(f"target column not found: {target!r}")
    if task not in {None, CLASSIFICATION, REGRESSION}:
        raise ValueError("task must be classification, regression, or None")
    if not isinstance(feature_columns, list) or not feature_columns:
        raise ValueError("select at least one input feature")
    if len(feature_columns) != len(set(feature_columns)):
        raise ValueError("input features must not contain duplicates")
    if target in feature_columns:
        raise ValueError("target must not also be an input feature")
    missing_columns = [column for column in feature_columns if column not in frame.columns]
    if missing_columns:
        raise ValueError(f"input feature columns not found: {missing_columns}")
    if high_cardinality_threshold < 2:
        raise ValueError("high_cardinality_threshold must be at least 2")
    if not 0 <= imbalance_threshold < 0.5:
        raise ValueError("imbalance_threshold must be in [0, 0.5)")
    if not 0 < identifier_unique_threshold <= 1:
        raise ValueError("identifier_unique_threshold must be in (0, 1]")

    y = cast(pd.Series, frame[target])
    if y.notna().sum() == 0:
        raise ValueError("target has no non-missing observations")
    resolved_task = task or infer_problem_type(y)["suggested"]
    rows = int(len(frame))
    numeric_features = [column for column in feature_columns if _column_family(frame[column]) == "numeric"]
    categorical_features = [column for column in feature_columns if _column_family(frame[column]) == "categorical"]
    unsupported_features = [column for column in feature_columns if _column_family(frame[column]) in {"datetime", "unsupported"}]
    missing_counts = {str(column): int(frame[column].isna().sum()) for column in feature_columns if frame[column].isna().any()}
    constants = [str(column) for column in feature_columns if frame[column].nunique(dropna=True) <= 1]
    high_cardinality = [
        str(column) for column in categorical_features
        if int(frame[column].nunique(dropna=True)) >= high_cardinality_threshold
    ]
    identifiers: dict[str, dict[str, Any]] = {}
    for column in feature_columns:
        non_null = frame[column].dropna()
        ratio = float(non_null.nunique() / len(non_null)) if len(non_null) else 0.0
        name_hint = _identifier_name(column)
        if name_hint or (len(non_null) >= 10 and ratio >= identifier_unique_threshold):
            identifiers[str(column)] = {"unique_ratio": ratio, "name_hint": name_hint}

    class_distribution: list[dict[str, Any]] = []
    minority_share: float | None = None
    target_summary: dict[str, Any] = {}
    if resolved_task == CLASSIFICATION:
        counts = y.value_counts(dropna=True, sort=False)
        total = int(counts.sum())
        class_distribution = [
            {"label": str(label), "count": int(count), "share": float(count / total) if total else 0.0}
            for label, count in counts.items()
        ]
        minority_share = float(counts.min() / total) if len(counts) and total else None
    else:
        numeric_values = np.asarray(pd.to_numeric(y.dropna(), errors="coerce"), dtype=np.float64)
        finite_target = numeric_values[np.isfinite(numeric_values)]
        target_summary = {
            "count": int(len(finite_target)),
            "non_numeric_or_non_finite": int(y.notna().sum() - len(finite_target)),
            "mean": float(np.mean(finite_target)) if len(finite_target) else None,
            "std": float(np.std(finite_target, ddof=1)) if len(finite_target) > 1 else None,
            "minimum": float(np.min(finite_target)) if len(finite_target) else None,
            "q25": float(np.quantile(finite_target, 0.25)) if len(finite_target) else None,
            "median": float(np.median(finite_target)) if len(finite_target) else None,
            "q75": float(np.quantile(finite_target, 0.75)) if len(finite_target) else None,
            "maximum": float(np.max(finite_target)) if len(finite_target) else None,
        }


    leakage_tokens = {"after", "future", "post", "outcome", "result", "label", "target", "actual", "realized"}
    target_tokens = {token for token in re.split(r"[^a-z0-9]+", str(target).casefold()) if token}
    leakage_hints = []
    for column in feature_columns:
        tokens = {token for token in re.split(r"[^a-z0-9]+", str(column).casefold()) if token}
        if tokens & leakage_tokens or tokens & target_tokens:
            leakage_hints.append(str(column))

    duplicate_rows = int(frame.duplicated().sum()) if rows and len(frame.columns) else 0
    target_missing = int(y.isna().sum())
    class_imbalance = resolved_task == CLASSIFICATION and minority_share is not None and minority_share < imbalance_threshold
    rows_per_feature = float(rows / len(feature_columns)) if feature_columns else 0.0
    warnings: list[str] = []
    if rows == 0:
        warnings.append("Aineistossa ei ole rivejä.")
    if target_missing:
        warnings.append(f"Kohteesta puuttuu {target_missing} riviä; ohjatussa opetuksessa nämä rivit eivät voi osallistua sovitukseen.")
    if missing_counts:
        warnings.append("Syötepiirteissä on puuttuvia arvoja; imputointi sovitetaan koulutusosassa.")
    if class_imbalance:
        warnings.append(f"Pienimmän luokan osuus on {minority_share:.1%}, alle käyttäjän tarkastelurajan {imbalance_threshold:.1%}; tarkista luokkakohtaiset mittarit.")
    if high_cardinality:
        warnings.append("Korkeakardinaliteettiset kategoriset piirteet voivat kasvattaa one-hot-matriisia tai ylisovittaa.")
    if identifiers:
        warnings.append("Tunniste-ehdokkaat ovat heuristisia; varmista, etteivät ne koodaa rivi- tai kohdetietoa.")
    if constants:
        warnings.append("Vakiopiirteet eivät erottele rivejä; tarkista lähde ja valitut piirteet.")
    if leakage_hints:
        warnings.append("Nimiperusteinen vuotovihje löytyi; sarakenimi ei yksin vahvista vuotoa.")
    if duplicate_rows:
        warnings.append(f"Löytyi {duplicate_rows} täsmälleen duplikaattiriviä; toistuvat henkilöt/ryhmät voivat vuotaa jakojen välillä.")
    if rows_per_feature < 10:
        warnings.append(f"Rivejä/piirre-suhde on {rows_per_feature:.2f}; mallin kapasiteetti ja validoinnin epävarmuus kannattaa arvioida.")
    if unsupported_features:
        warnings.append("Valituissa piirteissä on datetime- tai muuten tukematon tyyppi; muunna tai poista ne tietoisesti ennen koulutusta.")
    if resolved_task == REGRESSION and target_summary.get("non_numeric_or_non_finite"):
        warnings.append("Regressiokohteessa on ei-numeerisia tai äärettömiä arvoja; muunna ne tietoisesti ennen sovitusta.")
    if y.nunique(dropna=True) < 2:
        warnings.append("Kohteessa havaitaan alle kaksi erillistä arvoa; opetettava malli ei voi erottaa luokkia/arvoja.")

    limitations = [
        "Arvio kuvaa vain valittua aineistoa ja piirteitä; se ei takaa ennustettavuutta, edustavuutta tai käyttökelpoisuutta.",
        "Nimi- ja uniikkiusvihjeet eivät todista tunnistetta tai datavuotoa; ajallinen ja liiketoimintaprosessin vuoto vaatii domain-tarkistuksen.",
        "Rivi-/piirre-suhde ei yksin mittaa mallin monimutkaisuutta, havaintojen riippuvuutta tai tarvittavaa otoskokoa.",
        "Täsmälleen duplikaattirivien tarkistus ei tunnista kaikkia saman asiakkaan tai kohteen toistuvia havaintoja; ryhmäjako voi olla tarpeen.",
    ]
    return {
        "rows": rows,
        "features": len(feature_columns),
        "task": resolved_task,
        "numeric_features": [str(column) for column in numeric_features],
        "categorical_features": [str(column) for column in categorical_features],
        "unsupported_features": [str(column) for column in unsupported_features],
        "missing_feature_counts": missing_counts,
        "target_missing": target_missing,
        "class_distribution": class_distribution,
        "target_summary": target_summary,
        "minority_share": minority_share,
        "class_imbalance": bool(class_imbalance),
        "high_cardinality_features": high_cardinality,
        "potential_identifiers": identifiers,
        "constant_features": constants,
        "potential_leakage_features": leakage_hints,
        "duplicate_rows": duplicate_rows,
        "rows_per_feature": rows_per_feature,
        "warnings": warnings,
        "limitations": limitations,
        "suitability_conclusion": "not_assessed",
        "thresholds": {
            "high_cardinality": high_cardinality_threshold,
            "imbalance_share": imbalance_threshold,
            "identifier_unique_ratio": identifier_unique_threshold,
        },
    }


def recommend_algorithms(
    frame: pd.DataFrame,
    feature_columns: list[Any],
    task: str,
    *,
    target_column: Any | None = None,
    interpretability: str = "balanced",
    training_speed: str = "balanced",
    nonlinear_relationships: bool | None = None,
    computational_constraints: str = "balanced",
    high_cardinality_threshold: int = 50,
    imbalance_threshold: float = 0.10,
) -> list[dict[str, Any]]:
    """Return several contextual candidates and trade-offs, not a universal winner."""
    if task not in {CLASSIFICATION, REGRESSION}:
        raise ValueError("task must be classification or regression")
    if high_cardinality_threshold < 2 or not 0 <= imbalance_threshold < 0.5:
        raise ValueError("recommendation thresholds are outside their supported range")
    if not isinstance(frame, pd.DataFrame) or not frame.columns.is_unique:
        raise ValueError("frame must be a DataFrame with unique column names")
    if not isinstance(feature_columns, list) or not feature_columns:
        raise ValueError("select at least one feature")
    if any(column not in frame.columns for column in feature_columns):
        raise ValueError("one or more selected features are missing from the dataset")
    if target_column is not None and target_column not in frame.columns:
        raise ValueError("target_column is not present in the dataset")
    for value, allowed, label in (
        (interpretability, {"high", "balanced", "low"}, "interpretability"),
        (training_speed, {"fast", "balanced", "flexible"}, "training_speed"),
        (computational_constraints, {"tight", "balanced", "flexible"}, "computational_constraints"),
    ):
        if value not in allowed:
            raise ValueError(f"{label} must be one of {sorted(allowed)}")
    rows = int(len(frame))
    columns = len(feature_columns)
    numeric = sum(_column_family(frame[column]) == "numeric" for column in feature_columns)
    categorical = sum(_column_family(frame[column]) == "categorical" for column in feature_columns)
    unsupported = [column for column in feature_columns if _column_family(frame[column]) not in {"numeric", "categorical"}]
    high_cardinality = any(
        frame[column].nunique(dropna=True) >= high_cardinality_threshold
        for column in feature_columns if _column_family(frame[column]) == "categorical"
    )
    minority_share = None
    if task == CLASSIFICATION and target_column is not None:
        counts = frame[target_column].value_counts(dropna=True)
        if len(counts) > 1 and counts.sum():
            minority_share = float(counts.min() / counts.sum())
    imbalanced = minority_share is not None and minority_share < imbalance_threshold
    if nonlinear_relationships is None:
        nonlinear_relationships = True

    candidates = [key for key, guide in MODEL_GUIDES.items() if guide["task"] == task]
    ranked: list[tuple[float, str, list[str]]] = []
    for key in candidates:
        guide = MODEL_GUIDES[key]
        points = 0.0
        reasons: list[str] = []
        linear = key in {"logistic_regression", "linear_regression", "ridge_regression", "lasso_regression"}
        simple = key in {"decision_tree_classifier", "decision_tree_regressor", "gaussian_naive_bayes"}
        heavy = key in {"random_forest_classifier", "random_forest_regressor", "gradient_boosting_classifier", "gradient_boosting_regressor", "hist_gradient_boosting_classifier", "hist_gradient_boosting_regressor", "support_vector_classifier"}
        local = key == "k_nearest_neighbors_classifier"
        if interpretability == "high":
            points += 3 if linear else 2 if simple else -1
            if linear or simple:
                reasons.append("tulkittavuus tai selkeä vertailutaso on painotettu")
        elif interpretability == "low":
            points += 1 if heavy else 0
        if training_speed == "fast":
            points += 2 if linear or simple else -1 if heavy or local else 0
            if linear or simple:
                reasons.append("nopeaa kokeilua on painotettu")
        if rows > 10_000:
            points += 2 if key.startswith("hist_gradient_boosting") else 1 if linear else -2 if local or key == "support_vector_classifier" else 0
            if key.startswith("hist_gradient_boosting"):
                reasons.append("suurempi rivimäärä voi sopia histogrammipohjaiseen boosting-menetelmään")
        elif rows < 500:
            points += 1 if linear or simple else -0.5 if heavy else 0
            if linear or simple:
                reasons.append("pienemmässä aineistossa yksinkertaisempi ehdokas on hyödyllinen vertailukohta")
        if nonlinear_relationships:
            points += 2 if not linear else -0.5
            if not linear:
                reasons.append("epälineaaristen suhteiden mahdollisuus on huomioitu")
        elif linear:
            points += 1
            reasons.append("lineaarinen oletus vastaa käyttäjän valintaa")
        if imbalanced and task == CLASSIFICATION:
            points += 1 if key in {"logistic_regression", "decision_tree_classifier", "random_forest_classifier", "support_vector_classifier"} else 0
            if key in {"logistic_regression", "decision_tree_classifier", "random_forest_classifier", "support_vector_classifier"}:
                reasons.append("luokkatasapainon hallinta on mahdollinen, mutta mittarivalinta on tärkeämpi kuin mallinimi")
        if high_cardinality and key in {"hist_gradient_boosting_classifier", "hist_gradient_boosting_regressor", "gaussian_naive_bayes"}:
            points -= 1
            reasons.append("one-hot-koodauksen leveys voi kasvattaa muistinkäyttöä")
        if computational_constraints == "tight":
            points += 1 if linear or simple else -1 if heavy or local else 0
        if unsupported:
            reasons.append("valituissa piirteissä on tyyppi, joka pitää muuntaa ennen sovitusta")
        if numeric and categorical:
            reasons.append(f"sekapohjaiset piirteet ({numeric} numeerista, {categorical} kategorista) esikäsitellään putkessa")
        ranked.append((points, key, reasons))

    ranked.sort(key=lambda item: (-item[0], item[1]))
    return [
        {
            "key": key,
            "name": MODEL_GUIDES[key]["name"],
            "definition": MODEL_GUIDES[key]["definition"],
            "advantages": MODEL_GUIDES[key]["advantages"],
            "limitations": MODEL_GUIDES[key]["limitations"],
            "use_cases": MODEL_GUIDES[key]["use_cases"],
            "tradeoffs": MODEL_GUIDES[key]["tradeoffs"],
            "cost": MODEL_GUIDES[key]["cost"],
            "interpretability": MODEL_GUIDES[key]["interpretability"],
            "hyperparameters": MODEL_GUIDES[key]["hyperparameters"],
            "common_mistakes": MODEL_GUIDES[key]["common_mistakes"],
            "reasons": reasons or ["Soveltuvuus riippuu datan muodostumistavasta ja validointituloksista."],
            "fit_notes": {
                "rows": rows,
                "features": columns,
                "numeric_features": numeric,
                "categorical_features": categorical,
                "minority_class_share": minority_share,
                "computational_constraints": computational_constraints,
            },
        }
        for _, key, reasons in ranked[:6]
    ]
