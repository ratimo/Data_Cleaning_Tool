from __future__ import annotations

from copy import deepcopy
from typing import Any

import streamlit as st


STATUS_LABELS = {
    "informational": "Tiedoksi",
    "review": "Kannattaa tarkistaa",
    "potential_issue": "Mahdollinen ongelma tässä käyttötarkoituksessa",
}


def _entry(name: str, definition: str, calculation: str, interpretation: str, concerns: str, ml: str, actions: str) -> dict[str, str]:
    return {
        "name": name,
        "definition": definition,
        "calculation": calculation,
        "interpretation": interpretation,
        "potential_concerns": concerns,
        "ml_relevance": ml,
        "suggested_actions": actions,
    }


METRIC_EXPLANATIONS: dict[str, dict[str, str]] = {
    "rows": _entry(
        "Rivimäärä",
        "Aineiston tietueiden eli havaintorivien määrä.",
        "Lasketaan DataFrame-rivien lukumäärästä; otsikkorivi ei kuulu laskentaan.",
        "Suurempi määrä voi lisätä tarkkuutta, mutta ei yksin kerro edustavuudesta tai laadusta.",
        "Pieni otos, valikoitunut otanta tai toistuvat tietueet voivat rajoittaa päätelmiä.",
        "Pienet aineistot voivat tuottaa epävakaita arvioita. Rivimäärä vaikuttaa myös muistin ja koulutuksen tarpeeseen.",
        "Tarkista otannan kattavuus, havaintojen riippumattomuus ja riittävä määrä jokaista kohdeluokkaa.",
    ),
    "columns": _entry(
        "Sarakemäärä",
        "Aineiston muuttujien määrä.",
        "DataFrame-sarakkeiden lukumäärä.",
        "Suurempi määrä voi kuvata laajempaa tietosisältöä tai tarpeettomia, päällekkäisiä piirteitä.",
        "Monet piirteet suhteessa havaintoihin voivat lisätä ylisovittamisen riskiä.",
        "Piirteiden määrä vaikuttaa muistinkulutukseen, mallin monimutkaisuuteen ja valinnan tarpeeseen.",
        "Tunnista tunnisteet, vakiot ja päällekkäiset piirteet ennen mallinnusta.",
    ),
    "missing_count": _entry(
        "Puuttuvien arvojen määrä",
        "Soluja, joissa arvo puuttuu tai pandas tulkitsee arvon puuttuvaksi.",
        "Sarakkeen tai taulukon `isna()`-arvojen summa.",
        "Nolla tarkoittaa, ettei puuttuvia arvoja havaittu käytetyllä lukutavalla. Määrä ei yksin kerro puuttumisen syytä.",
        "Puuttuvuus voi olla satunnaista tai liittyä ryhmään, aikaan tai mittausprosessiin; poistaminen voi muuttaa otosta.",
        "Monet algoritmit eivät hyväksy puuttuvia arvoja. Imputointi voi lisätä harhaa, jos puuttumismekanismi sivuutetaan.",
        "Vertaa puuttuvuutta kohderyhmittäin; valitse säilytys, imputointi tai rivien poisto käyttötapauksen perusteella.",
    ),
    "missing_percent": _entry(
        "Puuttuvuus (%)",
        "Puuttuvien solujen osuus laskennan soluista.",
        "Puuttuvien solujen määrä / rivien ja sarakkeiden tulo × 100; sarakkeessa puuttuvat / rivit × 100.",
        "Nolla kertoo havaittujen solujen täydellisyydestä. Korkea osuus kertoo vähäisestä havaintomäärästä kyseisessä kentässä, ei automaattisesti virheestä.",
        "Imputointi voi vääristää jakaumaa; täydellisten rivien poisto voi aiheuttaa valikoitumisharhaa ja pienentää otosta.",
        "Kohdemuuttujan puuttuvat arvot estävät yleensä kyseisten rivien ohjatun opetuksen; piirteiden imputointi sovitetaan vain koulutusdataan.",
        "Tutki puuttumisen syy ja jakauma. Vertaile imputointia, puuttuvuuden ilmaisinta ja käyttötapaukseen sopivaa poistamista.",
    ),
    "duplicate_rows": _entry(
        "Duplikaattirivit",
        "Täsmälleen aiemmin esiintyneiden kokonaisten rivien lukumäärä.",
        "Pandas `DataFrame.duplicated()` oletusarvoisesti säilyttää ensimmäisen esiintymän ja laskee muut.",
        "Nolla tarkoittaa, ettei täydellisiä duplikaatteja löytynyt. Duplikaatit voivat olla kelvollisia tapahtumia.",
        "Poistaminen voi hävittää toistuvia mutta todellisia tapahtumia; lähes-identtiset duplikaatit eivät näy tässä luvussa.",
        "Duplikaatit voivat painottaa havaintoja tai aiheuttaa train/test-vuodon, jos saman kohteen rivejä päätyy molempiin osiin.",
        "Määritä tietueen yksikäsitteisyys liiketoimintasäännön mukaan ja ryhmittele jako tarvittaessa entiteetin mukaan.",
    ),
    "memory_bytes": _entry(
        "Muistinkulutus",
        "DataFramen arvioitu muistinkäyttö, mukaan lukien indeksin ja objektien arvioitu koko.",
        "Pandas `memory_usage(index=True, deep=True).sum()`.",
        "Suurempi arvo kuvaa muistitarvetta, ei datan laatua.",
        "Syvä objektimuistin arvio on likimääräinen eikä sisällä kaikkia käsittelyn väliaikaisia kopioita.",
        "Suuret piirrejoukot ja one-hot-koodaus voivat kasvattaa koulutuksen muistivaatimuksia.",
        "Tarkista tietotyypit, tarpeettomat kopiot ja korkean kardinaliteetin koodaus ennen skaalausta tuotantoon.",
    ),
    "numeric_columns": _entry(
        "Numeeriset sarakkeet",
        "Sarakkeet, jotka tunnistetaan tallennustyypin perusteella numeerisiksi.",
        "Pandas-numeeriset tietotyypit, Boolean-sarakkeet pois lukien.",
        "Lukumäärä kuvaa tunnistusta, ei sitä, että sarake olisi tarkoituksenmukainen mallipiirre.",
        "Numeroksi tallennetut kategoriakoodit voivat näyttää jatkuvilta muuttujilta.",
        "Skaalaus voi olla hyödyllinen lineaarisille ja etäisyysperusteisille malleille; puhdas tunniste ei yleensä ole mitta.",
        "Tarkista yksiköt, arvon semantiikka, vakiot ja tunniste-ehdokkaat ennen mallin valintaa.",
    ),
    "categorical_columns": _entry(
        "Kategoriset sarakkeet",
        "Sarakkeet, joita ei tunnisteta numeerisiksi, Boolean- tai datetime-muuttujiksi.",
        "Profiloinnin tyyppipäätelmä; voi sisältää teksti- ja luokkatyyppejä.",
        "Kategorinen muuttuja tarvitsee mallille sopivan esityksen; luokkien järjestystä ei päätellä tekstistä.",
        "Kirjoitusasujen hajonta ja korkea kardinaliteetti voivat kasvattaa luokkien määrää.",
        "Koodausmenetelmä vaikuttaa ulottuvuuteen, ylisovittamiseen ja siihen, miten uudet luokat käsitellään.",
        "Tarkista kategoriat, harvinaiset luokat, puuttuvat arvot ja onko järjestys aidosti olemassa.",
    ),
    "boolean_columns": _entry(
        "Boolean-sarakkeet",
        "True/False-arvoiksi tunnistetut sarakkeet.",
        "Boolean-tallennustyyppi tai sarake, jonka ei-puuttuvat Python-arvot ovat bool-tyyppisiä.",
        "Luokat ovat kaksijakoisia; puuttuva arvo on erillinen tila eikä False.",
        "Merkkijonoarvoja kuten 'yes/no' ei välttämättä tunnisteta Booleaniksi ilman sääntöä.",
        "Boolean voidaan yleensä koodata binääriseksi piirteeksi, mutta puuttuvuus ja kohteen luokkajakauma on tarkistettava.",
        "Tarkista luokkamerkitykset ja säilytä puuttuva tila erillisenä, jos se on informatiivinen.",
    ),
    "datetime_columns": _entry(
        "Aikasarakkeet",
        "Natiiviksi datetime-tyypiksi tai päivämäärätekstiksi päätellyt sarakkeet.",
        "Natiivi pandas-datetime tai tekstiarvojen onnistuneeseen jäsennykseen perustuva heuristiikka.",
        "Aikaleima voi kuvata tapahtuma-aikaa, ei välttämättä mitta-arvoa.",
        "Virheellinen tulkinta, aikavyöhykkeet ja tulevaisuuden tieto voivat johtaa virheellisiin analyyseihin.",
        "Aikaleima muunnetaan tavallisesti piirteiksi; aikaperusteisessa mallinnuksessa jako on tehtävä kronologisesti.",
        "Tarkista aikavyöhyke, aikajänne, puuttuvat ajat ja ettei piirteisiin päädy ennustehetken jälkeistä tietoa.",
    ),
    "quality_score": _entry(
        "Data Quality Score",
        "Sovelluskohtainen yleismittari täydellisyydelle ja täsmällisten duplikaattirivien puuttumiselle.",
        "100 × (täydellisyys × täydellisyyspaino + uniikkius × (1 − paino)); täydellisyys = ei-puuttuvat solut / kaikki solut, uniikkius = 1 − duplikaattirivit / rivit. Oletuspainot ovat 70% / 30%; koodin täydellisyyspainoa voi muuttaa.",
        "Korkeampi arvo tarkoittaa parempaa tulosta vain näissä kahdessa mitatussa ulottuvuudessa.",
        "Validiteettia, yhdenmukaisuutta, ajantasaisuutta, edustavuutta ja semanttista oikeellisuutta ei arvioida ilman sääntöjä.",
        "Korkeampi pistemäärä ei takaa parempaa yleistymistä, tasapainoista kohdetta tai sopivuutta valittuun malliin.",
        "Lue painot ja ulottuvuudet; määritä toimialakohtaiset validointisäännöt ja arvioi malli erillisellä holdout-datalla.",
    ),
    "unique_count": _entry(
        "Uniikkien arvojen määrä",
        "Eri ei-puuttuvien arvojen määrä sarakkeessa.",
        "Pandas `nunique(dropna=True)`.",
        "Arvo riippuu otoskoosta ja sarakkeen tarkoituksesta; suuri määrä ei itsessään ole virhe.",
        "Tunnisteissa lähes jokainen arvo voi olla uniikki; luokissa kirjoitusasujen erot voivat kasvattaa lukua.",
        "Kategorisen piirteen uniikkien arvojen määrä vaikuttaa koodauksen kokoon ja ylisovittamisen riskiin.",
        "Vertaa uniikkien määrää rivimäärään ja tarkista, onko muuttuja tunniste, vapaa teksti vai rajattu luokka.",
    ),
    "cardinality": _entry(
        "Kardinaliteetti",
        "Kategorisen muuttujan erilaisten ei-puuttuvien luokkien lukumäärä.",
        "Kardinaliteetti = uniikkien ei-puuttuvien arvojen määrä; korkean kardinaliteetin raja on käyttäjän valitsema heuristiikka.",
        "Tulkinta riippuu muuttujan merkityksestä, rivimäärästä ja suunnitellusta koodauksesta.",
        "Harvinaiset kategoriat ja tunnisteet voivat tuottaa laajan, epävakaan esityksen.",
        "One-hot voi paisuttaa ominaisuustilaa; target encoding voi vuotaa kohdetietoa, jos sitä ei soviteta vain koulutusfoldissa.",
        "Tarkastele harvinaisuuksia. Harkitse domain-sääntöjä tai koulutusfold-suojattua koodausta; älä yhdistä merkityksiä automaattisesti.",
    ),
    "mean": _entry(
        "Keskiarvo",
        "Havaintojen aritmeettinen keskipiste.",
        "Äärellisten numeeristen arvojen summa / arvojen lukumäärä.",
        "Keskiarvo kuvaa jakaumaa, mutta poikkeavat havainnot vaikuttavat siihen voimakkaasti.",
        "Vinous, ääriarvot tai valikoitunut otos voivat tehdä keskiarvosta epätyypillisen arvon.",
        "Keskiarvoimputointi pienentää usein hajontaa ja imputointiparametri on opittava koulutusdatasta.",
        "Vertaa mediaaniin ja jakaumakaavioon; imputoinnin sopivuus riippuu jakaumasta ja puuttuvuuden mekanismista.",
    ),
    "median": _entry(
        "Mediaani",
        "Järjestettyjen havaintojen keskimmäinen arvo.",
        "50. persentiili äärellisistä numeerisista arvoista.",
        "Mediaani jakaa havainnot karkeasti kahtia ja kestää keskiarvoa paremmin ääriarvoja.",
        "Se ei kuvaa jakauman muotoa eikä poista valikoituneen aineiston harhaa.",
        "Mediaani-imputointi on usein robustimpi vinoissa jakaumissa, mutta sen arvo sovitetaan vain koulutusjoukosta.",
        "Tarkista jakauma ja ryhmäkohtaiset erot ennen imputointia.",
    ),
    "std": _entry(
        "Keskihajonta",
        "Kuvaa numeeristen havaintojen hajontaa keskiarvon ympärillä.",
        "Otoskeskihajonta: neliöjuuri neliöpoikkeamien summasta / (n−1); äärellisistä arvoista.",
        "Suuri arvo tarkoittaa laajempaa hajontaa alkuperäisissä yksiköissä. Arvoa ei voi verrata eri mittayksiköiden välillä suoraan.",
        "Herkkä ääriarvoille; pieni hajonta voi myös johtua vakiopiirteestä.",
        "Etäisyys- ja gradienttipohjaiset menetelmät ovat piirteiden mittakaavalle herkkiä; puun haaroitus yleensä vähemmän.",
        "Tarkista mittayksiköt ja jakauma. Sovita tarvittaessa skaalaus vain koulutusdataan ja siirrä samat parametrit holdout-dataan.",
    ),
    "minimum": _entry(
        "Minimi",
        "Pienin äärellinen numeerinen arvo.",
        "Äärellisten numeeristen arvojen pienin arvo.",
        "Kuvaa havaitun aineiston alarajaa, ei välttämättä sallittua liiketoiminta-arvoa.",
        "Syöttövirhe, koodattu puuttuva arvo tai epätavallinen mutta kelvollinen ääriarvo voi olla minimi.",
        "MinMax-skaalaus käyttää minimiä koulutusdatasta; uudet arvot voivat mennä sovitetun välin ulkopuolelle.",
        "Vertaa lähde- ja domain-rajoihin ennen arvon rajaamista tai poistamista.",
    ),
    "maximum": _entry(
        "Maksimi",
        "Suurin äärellinen numeerinen arvo.",
        "Äärellisten numeeristen arvojen suurin arvo.",
        "Kuvaa havaitun aineiston ylärajaa, ei automaattisesti virhettä.",
        "Yksittäinen mittausvirhe voi venyttää jakaumaa; äärimmäinen arvo voi myös olla aidosti tärkeä.",
        "MinMax-skaalauksen opitut maksimit ja myöhempien arvojen käyttäytyminen vaikuttavat uuteen dataan.",
        "Tutki alkuperäistä havaintoa, mittayksikköä ja prosessia ennen capping- tai poistopäätöstä.",
    ),
    "q1": _entry(
        "Ensimmäinen kvartiili (Q1)",
        "Arvo, jonka alapuolelle sijoittuu noin neljännes havainnoista.",
        "Empiirinen 25. persentiili; pandas käyttää valittua kvantiilimenetelmää.",
        "Kuvaa jakauman alempaa neljännestä; arvo riippuu otoksesta ja kvantiilimenetelmästä.",
        "Pienessä otoksessa kvartiili voi olla epävakaa.",
        "RobustScalerin IQR perustuu Q1:n ja Q3:n erotukseen; opi rajat vain koulutusdatasta.",
        "Tarkastele Q1:tä yhdessä mediaanin, Q3:n ja yksikkörajojen kanssa.",
    ),
    "q3": _entry(
        "Kolmas kvartiili (Q3)",
        "Arvo, jonka alapuolelle sijoittuu noin kolme neljännestä havainnoista.",
        "Empiirinen 75. persentiili; pandas käyttää valittua kvantiilimenetelmää.",
        "Kuvaa jakauman ylempää neljännestä; yksin ei osoita virheitä.",
        "Harva tai vino aineisto voi tuottaa epävakaan yläkvartiilin.",
        "Q3 osallistuu RobustScalerin ja IQR-poikkeamarajojen sovitukseen; parametrit on sovitettava koulutusdatasta.",
        "Vertaa maksimiin ja tarkasta, ovatko ääriarvot kelvollisia havaintoja.",
    ),
    "skewness": _entry(
        "Vinous (skewness)",
        "Kuvaa jakauman epäsymmetriaa.",
        "Pandas-funktiolla laskettu vinous äärellisistä arvoista; kyseessä on otoksen vinousarvio.",
        "Positiivinen vinous liittyy pidempään oikeaan häntään, negatiivinen pidempään vasempaan häntään. Nolla ei todista normaalijakaumaa.",
        "Arvio on herkkä ääriarvoille ja pienissä otoksissa epävakaa; raja-arvot eivät ole yleispäteviä.",
        "Jakauman vinous voi vaikuttaa lineaarisiin oletuksiin ja etäisyyksiin; puumallit ovat usein vähemmän herkkiä. Muunnos ei ole aina hyödyllinen.",
        "Tutki histogrammi ja prosessin semantiikka. Harkitse log-/Yeo–Johnson-tyyppistä muunnosta vain tarvittaessa ja sovi se koulutusdatalla.",
    ),
    "kurtosis": _entry(
        "Huipukkuus (kurtosis)",
        "Kuvaa jakauman häntien painoa ja ääriarvoherkkyyttä suhteessa normaalijakaumaan.",
        "Pandas `Series.kurt()` antaa korjatun Fisherin ylimääräisen huipukkuuden; normaalijakauman vertailuarvo on 0.",
        "Suurempi positiivinen arvo voi liittyä raskaampiin häntiin; negatiivinen arvo kevyempiin häntiin. Se ei yksin mittaa keskushuipun korkeutta.",
        "Ääriarvot ja pienet otokset vaikuttavat voimakkaasti.",
        "Häntien paino voi vaikuttaa keskiarvoon, varianssiin ja normaalisuuteen nojaaviin tilastomenetelmiin; puumallin tarve riippuu tehtävästä.",
        "Tarkista häntä havainnoista ja kuvioista. Älä poista arvoja pelkän kurtosis-luvun perusteella.",
    ),
    "outlier_count": _entry(
        "Poikkeamaehdokkaat",
        "Valitun tunnistussäännön ulkopuolelle jäävien arvojen määrä.",
        "Tässä profiilissa IQR: alle Q1−1,5×IQR tai yli Q3+1,5×IQR; laskenta käyttää äärellisiä numeerisia arvoja.",
        "Ehdokas erottuu valitulla säännöllä, mutta voi olla kelvollinen äärihavainto.",
        "IQR- ja Z-pistesäännöt voivat ohittaa monimuotoisen jakauman tai nimetä harvinaisen kelvollisen ryhmän poikkeamaksi.",
        "Poikkeamat voivat vaikuttaa keskiarvoihin ja etäisyyksiin; puumallit kestävät usein skaalaeroja mutta eivät ratkaise virheellisiä havaintoja.",
        "Tarkista havainto, mittayksikkö ja prosessi. Säilytä rivit, ellei korjaus- tai poistoperustetta tunneta.",
    ),
    "pearson": _entry(
        "Pearsonin korrelaatio",
        "Kahden numeerisen muuttujan lineaarisen yhteyden suuntaa ja voimakkuutta kuvaava kerroin.",
        "Kovarianssi jaettuna muuttujien keskihajontojen tulolla; tulos välillä −1…1.",
        "Etumerkki kuvaa lineaarisen yhteyden suuntaa. Korrelaatio ei osoita syy-seuraussuhdetta.",
        "Ääriarvot, epälineaarisuus, sekoittavat tekijät ja muuttunut havaintojoukko voivat muuttaa tulkintaa.",
        "Korkea piirre-piirre-korrelaatio voi vaikeuttaa lineaarikertoimien tulkintaa; se ei yksin vaadi sarakkeen poistoa.",
        "Käytä tarkistuskynnystä vain eksplisiittisesti valittuna. Tutki hajontakuviot, aineiston muodostus ja multikollineaarisuus mallikohtaisesti.",
    ),
    "spearman": _entry(
        "Spearmanin korrelaatio",
        "Kahden muuttujan monotonista yhteyttä kuvaava järjestyskorrelaatio.",
        "Pearsonin korrelaatio muuttujien järjestysluvuista; välillä −1…1.",
        "Korkea itseisarvo viittaa samansuuntaiseen tai vastakkaissuuntaiseen monotoniseen järjestykseen, ei välttämättä lineaariseen yhteyteen.",
        "Tasatulokset, pienet otokset ja epämonotoninen yhteys rajoittavat tulkintaa; korrelaatio ei ole kausaliteetti.",
        "Voi paljastaa monotonisia suhteita, joita Pearson ei tiivistä hyvin; mallin tarpeet riippuvat ominaisuusesityksestä.",
        "Piirrä muuttujapari ja tarkista domain-konteksti; älä käytä korrelaatiota yksin syy-seurausväitteenä.",
    ),
    "kendall": _entry(
        "Kendallin tau-korrelaatio",
        "Järjestysmuuttujien järjestysten yhtäpitävyyttä kuvaava mitta.",
        "Yhtäpitävien ja erimielisten havaintoparien normalisoitu erotus; välillä −1…1.",
        "Suurempi itseisarvo tarkoittaa vahvempaa järjestysyhteyttä; se ei tarkoita kausaliteettia.",
        "Tasatulokset, aineiston koko ja sidosten korjausmenetelmä vaikuttavat arvioon.",
        "Sopii järjestyssuhteiden tarkasteluun, mutta ei yksin ratkaise piirteiden valintaa tai mallin soveltuvuutta.",
        "Valitse menetelmä muuttujien asteikon ja kysymyksen mukaan; tarkista havaintoparit ja mahdolliset sekoittavat tekijät.",
    ),
    "class_imbalance": _entry(
        "Luokkajakauman epätasapaino",
        "Luokittelukohteen luokkien havaintomäärien ero.",
        "Pienimmän luokan osuus tai suurimman ja pienimmän luokan jakauma; tarkka mitta ilmoitetaan tuloksessa.",
        "Epätasainen jakauma voi tehdä tarkkuudesta harhaanjohtavan, mutta sopiva jakauma riippuu tehtävästä ja kustannuksista.",
        "Pieni luokka voi olla aliedustettu, mutta yhdistäminen tai tasapainotus voi hävittää merkitystä.",
        "Arvioi stratified split, luokkakohtaiset mittarit ja koulutusfoldiin rajattu resamplaus.",
        "Aseta tarkasteluraja itse ja valitse mittarit käyttötapauksen kustannusten perusteella.",
    ),
    "potential_identifier": _entry(
        "Tunniste-ehdokas",
        "Heuristiikka, joka liputtaa korkean yksilöllisyyden tai tunnisteeseen viittaavan nimen.",
        "Sarakkeen nimen osat ja/tai uniikkien arvojen suuri osuus; tämä ei ole varma tunnistus.",
        "Tunniste voi olla välttämätön rivien yhdistämiselle, mutta harvoin yleistettävä mittauspiirre.",
        "Tunnisteen käyttö voi johtaa ylisovittamiseen tai datavuotoon; sama henkilö voi jakautua train/test-osiin.",
        "Tarkista entiteetti- ja aikajako; käytä tunnistetta tarvittaessa ryhmittelyyn, älä automaattisesti piirteenä.",
        "Vahvista semantiikka, ennustetilanne ja jakotapa ennen poistamista tai malliin lisäämistä.",
    ),
    "constant_feature": _entry(
        "Vakiopiirre",
        "Piirre, jolla ei ole yhtään tai on enintään yksi eri ei-puuttuva arvo.",
        "Uniikkien ei-puuttuvien arvojen määrä ≤ 1 nykyisessä otoksessa.",
        "Vakiopiirre ei erottele rivejä tässä aineistossa, mutta voi muuttua tulevassa datassa.",
        "Pelkkä nykyinen vakio voi peittää lähdevirheen tai rajatun otoksen.",
        "Useimmat mallit eivät saa vakiopiirteestä ennustavaa vaihtelua; tulevan datan schema voi silti edellyttää saraketta.",
        "Varmista lähde, poista vain mallin piirrevalinnasta, älä muuta pysyvää schemaa ilman tarvetta.",
    ),
    "standardization": _entry(
        "Standardointi (Z-pisteytys)",
        "Numeerisen piirteen keskittäminen keskiarvoon ja skaalaaminen keskihajonnalla.",
        "(x − koulutusaineiston keskiarvo) / koulutusaineiston väestökeskihajonta; sovitetut arvot tallennetaan.",
        "Tuloksella ei ole alkuperäistä mittayksikköä. Se ei tarkoita kategoristen nimien harmonisointia.",
        "Ääriarvot vaikuttavat keskiarvoon ja hajontaan; vakiopiirre tarvitsee erikoiskäsittelyn.",
        "Usein hyödyllinen lineaarisille ja etäisyyspohjaisille malleille; puupohjaiset mallit tarvitsevat sitä yleensä vähemmän.",
        "Sovita vain koulutusdatalla ja käytä samoja sovitettuja parametreja validointi-, testi- ja tuotantodataan.",
    ),
    "normalization": _entry(
        "Numeerinen normalisointi (MinMax)",
        "Numeeristen arvojen lineaarinen skaalaus valitulle välille.",
        "(x − koulutusdatan minimi) / (maksimi − minimi), muunnettuna valittuun alaraja–yläraja-väliin.",
        "Tulos on numeerinen ja riippuu sovitetuista minimi- ja maksimiarvoista; se ei harmonisoi tekstikategorioita.",
        "Ääriarvot määrittävät välin; tuleva arvo voi jäädä koulutusdatan sovitetun välin ulkopuolelle.",
        "Voi auttaa etäisyys- ja gradienttipohjaisia menetelmiä; puumallit ovat usein vähemmän herkkiä.",
        "Sovita vain koulutusdatalla. Älä laske minimiä tai maksimia uudelleen testi- tai ennustedatasta.",
    ),
    "harmonization": _entry(
        "Kategorioiden harmonisointi",
        "Käyttäjän hyväksymä sääntö, joka mapittaa valitun sarakkeen tietyt alkuperäiset tekstiarvot kanoniseen nimeen.",
        "Vain hyväksytyt, sarakekohtaiset täsmämappingit sovelletaan; tunnistamaton arvo säilyy ennallaan.",
        "Kirjoitusasujen yhdenmukaistaminen on eri asia kuin semanttisesti samanarvoisten luokkien yhdistäminen.",
        "Fuzzy-pistemäärä ei ole todennäköisyys. Samankaltaiset merkkijonot voivat tarkoittaa eri asioita.",
        "Yhteinen sanasto voi vähentää vahingossa syntyneitä luokkia; koulutusdatan ulkopuoliset kategoriat pitää käsitellä eksplisiittisesti.",
        "Hyväksy, hylkää tai muokkaa jokainen sääntö. Älä yhdistä epäselviä tai herkkiä luokkia automaattisesti.",
    ),
    "imputation": _entry(
        "Imputointi",
        "Puuttuvan arvon korvaaminen valitulla arvolla tai säännöllä.",
        "Sääntö voi käyttää esimerkiksi koulutusaineistosta sovitettua keskiarvoa, mediaania, moodia tai vakioarvoa.",
        "Täytetty solu ei muutu alkuperäiseksi mittaukseksi; tarvittaessa puuttuvuusindikaattori säilytetään erikseen.",
        "Imputointi voi vääristää hajontaa, yhteyksiä tai ryhmien eroja.",
        "Täyttöarvot on opittava vain harjoitusjoukosta; koko datasta laskettu arvo vuotaa tietoa arviointijoukkoon.",
        "Vertaa imputointimenetelmiä, arvioi puuttumismekanismi ja säilytä fit-parametrit jatkomuunnoksia varten.",
    ),
    "fit_transform": _entry(
        "Fit / Transform ja datavuoto",
        "Fit oppii esikäsittelyn parametrit koulutusdatasta; transform soveltaa niitä uusiin riveihin muuttamatta opittuja parametreja.",
        "Fit tallentaa käytettyjen sarakkeiden tyypit sekä operaatiokohtaiset parametrit; transform lukee ne muuttamatta pipelinea.",
        "Koulutusdatan ulkopuolisen datan käyttäminen sovitukseen voi vuotaa arviointitietoa.",
        "Sama aineisto on joskus sekä esikäsittelyn sovitus- että myöhemmin jaetun testi-arvioinnin lähde.",
        "Pidä sovitus-, validointi- ja testijoukot erillään; sisäkkäisessä ristiinvalidoinnissa sovita jokaisessa foldissa erikseen.",
        "Sovi pipeline vain train-osaan ja käytä sen JSON-parametreja holdout-dataan; raportoi schema- ja unknown-category-varoitukset.",
    ),
    "outlier_percent": _entry(
        "Poikkeamien osuus",
        "Havaittujen poikkeamien osuus äärellisistä numeerisista arvoista.",
        "Poikkeamahavaintojen määrä / äärellisten numeeristen havaintojen määrä × 100.",
        "Osuus kuvaa valitun havaitsemissäännön tulosta, ei virheellisten havaintojen osuutta.",
        "Kynnys ja menetelmä muuttavat tulosta; poikkeava arvo voi olla aito ja olennainen.",
        "Ääriarvot voivat vaikuttaa keskiarvoon, hajontaan, etäisyyksiin ja tappiofunktioihin eri tavoin.",
        "Tarkista havaintoja ja prosessia. Älä poista rivejä pelkän prosenttiosuuden perusteella.",
    ),
    "iqr_rule": _entry(
        "IQR-poikkeamaraja",
        "Kvartiiliväliin perustuva raja, joka etsii keskimmäisestä jakaumasta kaukana olevia äärellisiä arvoja.",
        "IQR = Q3 − Q1; alaraja = Q1 − k × IQR; yläraja = Q3 + k × IQR. Sovelluksen oletus k=1.5 on säädettävä heuristiikka.",
        "Rajan ulkopuoliset havainnot ovat tarkistettavia ehdokkaita, eivät automaattisesti virheitä.",
        "Epäsymmetrinen jakauma, pienet otokset ja legitimiteetiltään poikkeavat tapaukset vaikuttavat tulkintaan.",
        "IQR on vähemmän herkkä ääriarvoille kuin keskiarvo/hajonta, mutta raja ei ratkaise mallin sopivuutta.",
        "Vertaa jakauman ja lähteen kontekstiin; muuta k-arvoa vain perustellusti ja dokumentoi se.",
    ),
    "zscore_threshold": _entry(
        "Z-pisteytyksen poikkeamaraja",
        "Etäisyys keskiarvosta keskihajonnan yksiköissä.",
        "z = (x − keskiarvo) / keskihajonta; sovellus merkitsee ehdokkaaksi, kun |z| ylittää käyttäjän rajan.",
        "Suuri itseisarvo kertoo kaukaisuudesta tämän keskiarvo/hajonta-mallin mukaan; se ei yksin osoita virhettä.",
        "Vinous ja ääriarvot voivat muuttaa keskiarvoa ja keskihajontaa; nollahajonnasta z-pisteitä ei voi tulkita.",
        "Herkkä mittakaavalle ja jakaumalle; ääriarvot voivat voimakkaasti vaikuttaa sovitettuihin arvoihin.",
        "Aseta raja kontekstin mukaan; tarkista mittaus, ryhmät ja mallin herkkyys ennen käsittelyä.",
    ),
    "frequency": _entry(
        "Luokan frekvenssi",
        "Kuinka monta riviä sisältää valitun kategorisen arvon.",
        "Arvon esiintymien lukumäärä; suhteellinen frekvenssi saadaan jakamalla se tarkastelun ei-puuttuvien arvojen määrällä.",
        "Pieni frekvenssi ei itsessään ole virhe; se voi kuvata harvinaista mutta merkityksellistä ryhmää.",
        "Puuttuvien arvojen käsittely ja ryhmittelytapa vaikuttavat nimittäjään.",
        "Harvinaiset luokat voivat tuottaa epävakaita arvioita tai encoding-haasteita.",
        "Tarkista luokan merkitys, jakauma ja arvioinnin ryhmäkohtaiset vaatimukset ennen yhdistämistä.",
    ),
    "similarity_score": _entry(
        "Merkkijonojen samankaltaisuuspisteet",
        "Normalisoitujen tekstiarvojen merkkijonoyhtäläisyyden pistemäärä.",
        "Sumeissa ehdotuksissa Pythonin SequenceMatcher-suhde skaalattuna 0–100:aan; muotoiluryhmissä täsmäavaimen osuma voi olla 100.",
        "Piste on ehdokkaiden järjestämiseen tarkoitettu heuristiikka, ei todennäköisyys oikealle semanttiselle vastaavuudelle.",
        "Lyhyet sanat, tunnisteet ja läheiset mutta erimerkityksiset nimet voivat saada harhaanjohtavan korkean pisteen.",
        "Virheellinen kategorioiden yhdistäminen voi kadottaa signaalia, muuttaa luokkajakaumaa ja vääristää arviointia.",
        "Tarkista alkuperäiset arvot ja konteksti; hyväksy vain eksplisiittisesti ja säilytä epävarmat luokat.",
    ),
    "schema_consistency": _entry(
        "Train/test-skeeman yhteensopivuus",
        "Vertailee koulutus- ja holdout-aineiston sarakenimiä sekä tietotyyppiperheitä.",
        "Raportoi puuttuvat vaaditut sarakkeet, ylimääräiset sarakkeet ja numeerinen/kategorinen/päivämäärä/boolean-perhe-ero.",
        "Sama sarakenimi ei takaa samaa semantiikkaa, yksikköä, luokkakoodausta tai ajallista saatavuutta.",
        "Skeeman yhtäläisyys ei havaitse kaikkia datavuotoja tai mittayksikön muutoksia.",
        "Puuttuva sarake tai yhteensopimaton tyyppi voi estää deterministisen transformin; uudet kategoriat vaativat politiikan.",
        "Tarkista skeema ja tuntemattomat luokat; muunna holdout sovitetulla pipeline-tilalla, älä fitillä.",
    ),
    "infinite_count": _entry(
        "Äärettömien arvojen määrä",
        "Positiivisen ja negatiivisen äärettömyyden sisältävien numeeristen solujen määrä.",
        "Laskee arvot, jotka ovat +∞ tai −∞; ne eivät ole sama asia kuin NaN-puuttuvat arvot.",
        "Nolla tarkoittaa, ettei äärettömiä arvoja havaittu kyseisessä sarakkeessa.",
        "Äärettömät arvot voivat syntyä nollalla jaosta, ylivuodosta tai lähdejärjestelmästä.",
        "Monet skaalaus- ja estimointimenetelmät eivät hyväksy äärettömyyttä tai voivat saada siitä epävakaita tuloksia.",
        "Selvitä lähde ja muunna tai käsittele äärettömät arvot eksplisiittisesti ennen mallin sovitusta.",
    ),
    "unique_percent": _entry(
        "Uniikkien arvojen osuus",
        "Uniikkien ei-puuttuvien arvojen määrä suhteessa sarakkeen ei-puuttuviin arvoihin.",
        "Uniikit ei-puuttuvat arvot / ei-puuttuvat arvot × 100.",
        "Korkea osuus voi kuvata tunnistetta, vapaata tekstiä tai aitoja yksilöllisiä mittauksia.",
        "Pienissä aineistoissa tai harvinaisissa ryhmissä osuus ei yksin paljasta sarakkeen tarkoitusta.",
        "Lähellä sataa oleva osuus voi tehdä kategorisesta encodingista kalliin tai ylisovittavan.",
        "Tarkista nimeä, frekvenssejä ja käyttötapausta yhdessä; älä luokittele saraketta ID:ksi vain tämän arvon perusteella.",
    ),
    "type_inference": _entry(
        "Päätelty tietotyyppi",
        "Sarakearvojen perusteella ehdotettu käytännöllinen tyyppiluokka.",
        "Tarkastelee pandas-dtypea ja havaittuja ei-puuttuvia arvoja; ei ole lähdejärjestelmän sopimus.",
        "Päätelmä voi poiketa tarkoitetusta liiketoimintatyypistä, etenkin tunnisteilla, sekalaisilla arvoilla ja päivämäärillä.",
        "Näyte- tai sarakekohtaiset poikkeukset voivat muuttaa tulkintaa; tyhjä sarake ei tarjoa arvoevidenssiä.",
        "Väärä tyyppi voi johtaa väärään encodingiin, skaalaukseen tai mallin ominaisuuteen.",
        "Varmista yksiköt ja semantiikka omistajalta; tee eksplisiittinen cast vain tunnetun säännön perusteella.",
    ),
    "accuracy": _entry(
        "Accuracy",
        "Oikein ennustettujen luokkarivien osuus arviointijoukossa.",
        "Oikeat luokittelut / arvioidut rivit.",
        "Suurempi tarkoittaa useampaa oikeaa ennustetta tässä jaossa; tulos ei yksin kuvaa vähemmistöluokan löytymistä.",
        "Jos 95% havainnoista kuuluu enemmistöluokkaan, aina enemmistöä ennustava malli saa 95% accuracyn mutta ohittaa kaikki vähemmistötapaukset.",
        "Arvioi rinnalla luokkakohtainen recall/precision, balanced accuracy, ROC/PR-AUC ja enemmistö-baseline.",
        "Valitse mittari virheiden kustannuksen ja luokkajakauman perusteella; tarkista confusion matrix.",
    ),
    "precision": _entry(
        "Precision (painotettu)",
        "Luokkakohtaisen oikeiden positiivisten osuuden painotettu keskiarvo.",
        "Per luokka TP/(TP+FP), keskiarvo painotettuna todellisten luokkien tukimäärällä.",
        "Suurempi tarkoittaa vähemmän vääriä positiivisia; painotus korostaa yleisiä luokkia.",
        "Painotettu luku voi peittää harvinaisen luokan heikon precisionin; positiivisen luokan valinta vaikuttaa tulkintaan.",
        "Tärkeä, kun väärä hälytys on kallis; tarkastele vähemmistöluokkaa erikseen epätasapainossa.",
        "Vertaa painotettua ja macro-lukua sekä luokkakohtaisia confusion matrix -soluja.",
    ),
    "recall": _entry(
        "Recall (painotettu)",
        "Luokkakohtaisen löytyneiden todellisten havaintojen osuuden painotettu keskiarvo.",
        "Per luokka TP/(TP+FN), keskiarvo painotettuna todellisten luokkien tukimäärällä.",
        "Suurempi tarkoittaa vähemmän ohitettuja havaintoja luokkien painot huomioiden.",
        "Painotettu recall voi peittää harvinaisen luokan ohitukset; recall ei kuvaa virheellisten hälytysten määrää.",
        "Tärkeä, kun väärän negatiivisen ennusteen kustannus on suuri.",
        "Tarkista vähemmistöluokan recall ja päätösrajan vaikutus; älä käytä painotettua lukua yksin.",
    ),
    "f1": _entry(
        "F1 (painotettu)",
        "Precisionin ja recallin harmoninen keskiarvo, painotettuna luokkien tukimäärillä.",
        "Per luokka 2×precision×recall/(precision+recall), tuki-painotettu keskiarvo.",
        "Suurempi tasapainottaa precisionia ja recallia valitulla averaging-tavalla.",
        "Painotettu F1 suosii yleisiä luokkia eikä huomioi true negative -havaintoja; macro-F1 painottaa luokkia tasan.",
        "Hyödyllinen precision-recall-kompromissina luokittelussa, mutta ei yksin vastaa kustannuksia.",
        "Vertaa macro-F1:een, luokkakohtaisiin lukuihin ja sovelluksen virhekustannuksiin.",
    ),
    "balanced_accuracy": _entry(
        "Balanced accuracy",
        "Luokkakohtaisten recall-arvojen keskiarvo, jolloin jokainen luokka saa saman painon.",
        "Luokkakohtaiset TP/(TP+FN)-arvot ja niiden makrokeskiarvo.",
        "Korkeampi tarkoittaa tasaisempaa luokkien tunnistamista; 0.5 voi olla sattuman taso binaarisessa tasapainoisessa asetelmassa, ei yleispätevä raja.",
        "Ei kuvaa precisionia tai virheiden kustannusta; pienet luokat tuovat epävarmuutta.",
        "Vähentää enemmistöluokan ylivaltaa epätasapainoisessa luokituksessa.",
        "Tarkastele rinnalla confusion matrixia ja luokkakohtaisia määriä.",
    ),
    "roc_auc": _entry(
        "ROC-AUC",
        "ROC-käyrän pinta-ala, joka kuvaa luokkien järjestyksellistä erottelua eri raja-arvoilla.",
        "True positive rate piirretään false positive ratea vasten; multiclassissa raportissa käytetään macro one-vs-rest -keskiarvoa.",
        "Suurempi tarkoittaa parempaa järjestystä tässä arviointijoukossa; arvo ei suoraan valitse päätösrajaa.",
        "Harvinainen positiivinen luokka voi näyttää kohtuulliselta ROC-AUC:ssa, vaikka precision olisi käyttökelvoton.",
        "Kuvaa todennäköisyyspisteiden erottelua; epätasapainossa PR-AUC voi olla informatiivisempi.",
        "Tarkastele PR-käyrää, positiivisen luokan määritelmää ja luokkajakaumaa.",
    ),
    "pr_auc": _entry(
        "PR-AUC / Average precision",
        "Precision-recall-käyrän yhteenveto valitulle positiiviselle luokalle; multiclassissa macro one-vs-rest.",
        "Average precision painottaa precisionia recall-käyrän muutosten mukaan.",
        "Suurempi kuvaa positiivisten tapausten löytymisen ja väärien hälytysten kompromissia.",
        "Riippuu positiivisen luokan valinnasta ja sen yleisyydestä; multiclass-makro ei ole sama kuin yksi binaarinen käyrä.",
        "Sopii harvinaisen positiivisen luokan arviointiin ROC-AUC:n rinnalle.",
        "Vertaa positiivisen luokan osuuteen ja luokkakohtaiseen precisioniin/recalliin.",
    ),
    "log_loss": _entry(
        "Log loss",
        "Todennäköisyysennusteen virhe, joka rankaisee erityisesti itsevarmoja vääriä luokka-arvioita.",
        "Oikean luokan negatiivisten log-todennäköisyyksien keskiarvo.",
        "Pienempi on parempi; arvo voi kasvaa rajatta.",
        "Riippuu todennäköisyyksien kalibroinnista ja luokkajakaumasta; ei vastaa suoraan osumatarkkuutta.",
        "Merkityksellinen, kun mallin todennäköisyyksiä käytetään päätöksenteossa.",
        "Varmista, että todennäköisyysennusteet ovat saatavilla ja kalibrointi on käyttötarkoitukseen sopiva.",
    ),
    "mae": _entry(
        "MAE",
        "Ennustevirheiden absoluuttinen keskiarvo.",
        "Mean(|ennuste − toteuma|).",
        "Pienempi on parempi; mittayksikkö on sama kuin kohdemuuttujalla.",
        "Ääriarvot vaikuttavat lineaarisesti; luku ei kuvaa virheen suuntaa tai häntää.",
        "Helppo tulkita regressiomallin tyypilliseksi absoluuttiseksi virheeksi alkuperäisessä yksikössä.",
        "Vertaa virhettä liiketoiminnan sallittuun poikkeamaan ja tarkastele residuaalijakaumaa.",
    ),
    "mse": _entry(
        "MSE",
        "Virheiden neliöiden keskiarvo.",
        "Mean((ennuste − toteuma)²).",
        "Pienempi on parempi; mittayksikkö on kohteen yksikön neliö.",
        "Neliöinti tekee mittarista herkästi ääriarvoja korostavan ja yksikkö on vaikeampi tulkita.",
        "Optimointitappiona yleinen; suuret virheet vaikuttavat voimakkaasti.",
        "Tarkastele RMSE:tä tai MAE:tä tulkittavammassa asteikossa.",
    ),
    "rmse": _entry(
        "RMSE",
        "Virheiden neliöiden keskiarvon neliöjuuri.",
        "sqrt(Mean((ennuste − toteuma)²)).",
        "Pienempi on parempi; yksikkö vastaa kohdemuuttujaa.",
        "Rankoo suuria virheitä MAE:tä voimakkaammin ja voi olla ääriarvoherkkä.",
        "Sopii, kun suurten poikkeamien kustannus kasvaa ja halutaan alkuperäinen mittayksikkö.",
        "Vertaa MAE:hen: suuri RMSE–MAE-ero voi viitata suuriin yksittäisiin virheisiin.",
    ),
    "r2": _entry(
        "R²",
        "Mallin neliövirheen suhteutus arviointijoukon keskiarvoa ennustavaan vakiomalliin.",
        "1 − mallin neliövirhesumma / keskiarvobaselinen neliövirhesumma.",
        "Suurempi on suhteellisesti parempi; negatiivinen arvo tarkoittaa baselinea heikompaa tulosta tällä joukolla.",
        "Ei ole yksiköllinen eikä universaali hyvän mallin raja; riippuu kohteen jakaumasta ja arviointijoukosta.",
        "Vertaa mallia yksinkertaiseen keskiarvoennusteeseen, mutta ei kerro syy-yhteydestä.",
        "Raportoi yhdessä MAE/RMSE:n kanssa ja tarkista testijoukon koko sekä virhejakauma.",
    ),
    "median_absolute_error": _entry(
        "Median absolute error",
        "Absoluuttisen ennustevirheen mediaani.",
        "Median(|ennuste − toteuma|).",
        "Pienempi on parempi; sama mittayksikkö kuin kohteessa.",
        "Kestää yksittäisiä suuria virheitä eikä kuvaa häntäriskiä tai virheen keskiarvoa.",
        "Kuvaa keskimmäistä virheen suuruutta regressiossa.",
        "Tarkastele rinnalla MAE:tä, RMSE:tä ja residuaalijakaumaa.",
    ),
    "mape": _entry(
        "MAPE",
        "Absoluuttisen virheen osuus toteuman itseisarvosta, prosentteina.",
        "100 × mean(|ennuste − toteuma| / |toteuma|); jätetään laskematta, jos toteumissa on nollia.",
        "Pienempi on parempi vain, kun suhteellinen virhe on mielekäs ja nimittäjät ovat riittävän suuria.",
        "Nolla tekee laskennan määrittelemättömäksi; lähellä nollaa olevat toteumat voivat paisuttaa arvoa ja MAPE on epäsymmetrinen.",
        "Voi olla ymmärrettävä prosenttivirheenä kohteille, joilla nollat ja hyvin pienet arvot eivät esiinny.",
        "Käytä MAE/RMSE:tä tai tarkoitukseen sopivaa vaihtoehtoa, jos kohteessa on nollia tai arvoja lähellä nollaa.",
    ),
    "generalization_gap": _entry(
        "Koulutus–validointi-ero",
        "Koulutusjoukon ja cross-validation-validointien ensisijaisen metriikan ero.",
        "Parempi-suunta huomioiva koulutustulos − CV-keskiarvo; raportoi myös foldien hajonta.",
        "Suurempi positiivinen ero voi olla ylisovittamisen tai fold-vaihtelun vihje, mutta yleispätevää rajaa ei aseteta.",
        "Pieni ero ei takaa käyttökelpoisuutta; koulutus- ja validointitulos voivat molemmat olla heikkoja.",
        "Ero kuvaa vain valittua metriikkaa ja validointijakoa; lopullinen testitulos jää erilliseksi.",
        "Vertaa baselineen, CV-hajontaan, aineiston rakenteeseen ja ennalta päätettyyn käyttötarkoitukseen.",
    ),
    "cv_std": _entry(
        "Cross-validation-hajonta",
        "Ensisijaisen validointimetriikan keskihajonta CV-foldeissa.",
        "Valittujen foldien tulosten otoskeskihajonta.",
        "Suurempi hajonta kertoo foldien tulosten vaihtelusta tässä jaossa; se ei yksin kerro syytä.",
        "Foldien määrä, aineiston koko, ryhmärakenne ja ajallinen järjestys vaikuttavat hajontaan.",
        "Epävakaat validointitulokset voivat heikentää mallin valinnan luotettavuutta.",
        "Tarkastele foldien määrää ja rakennetta sekä ryhmä-/aikajaon oikeellisuutta.",
    ),
    "training_time": _entry(
        "Koulutusaika",
        "Yhden lopullisen sovituksen kulunut aika tässä ympäristössä.",
        "Aikaleimojen erotus valitun mallin sovituksen ympärillä; CV-aika raportoidaan erikseen.",
        "Suurempi arvo tarkoittaa pidempää suoritusta nykyisessä ympäristössä, ei heikompaa ennustetta.",
        "Laitteisto, kuormitus ja aineiston koko vaikuttavat; ajoitukset eivät ole suoraan siirrettävissä toiseen koneeseen.",
        "Koulutus- ja ylläpitokustannus voi olla käytännön valintakriteeri.",
        "Vertaa samalla koneella samalla aineistolla ja huomioi myös ennustuksen viive.",
    ),
}


def explain_metric(metric_key: str) -> dict[str, str]:
    """Return structured, editable-by-caller documentation for one metric."""
    try:
        return deepcopy(METRIC_EXPLANATIONS[metric_key])
    except KeyError as error:
        raise KeyError(f"Unknown metric: {metric_key}") from error


def interpret_metric(metric_key: str, value: Any, context: dict[str, Any] | None = None) -> dict[str, str]:
    """Assign a contextual status; thresholds apply only when the caller supplies them."""
    if metric_key not in METRIC_EXPLANATIONS:
        raise KeyError(f"Unknown metric: {metric_key}")
    if value is None:
        return {
            "status": "informational",
            "label": STATUS_LABELS["informational"],
            "reason": "Arvoa ei voi laskea tästä aineistosta; tarkista, onko rivejä ja soveltuvia havaintoja riittävästi.",
        }
    context = context or {}
    status = "informational"
    reason = "Mittari esitetään kuvailevana tietona; arvoa ei luokitella yleispätevästi hyväksi tai huonoksi."

    if metric_key == "missing_percent":
        missing = float(value or 0)
        role = context.get("role")
        rows = context.get("rows")
        if missing <= 0:
            reason = "Tässä aineistossa ei havaittu puuttuvuutta tällä laskentatavalla."
        elif missing >= 100 and role in {"feature", "target"}:
            status = "potential_issue"
            reason = f"Sarake on {missing:g}% puuttuva ja valittu mallin {role}-rooliin; käyttökelpoisia havaintoja ei ole."
        else:
            status = "review"
            suffix = f" ({rows} riviä)" if rows is not None else ""
            reason = f"Tässä aineistossa puuttuvuus on {missing:g}%{suffix}; vaikutus riippuu puuttumisen syystä ja käyttötavasta."
    elif metric_key == "missing_count":
        count = int(value or 0)
        rows = int(context.get("rows", 0) or 0)
        role = context.get("role")
        if count <= 0:
            reason = "Puuttuvia arvoja ei havaittu."
        elif rows > 0 and count >= rows and role in {"feature", "target"}:
            status = "potential_issue"
            reason = f"Kaikki {rows} rivin arvot puuttuvat valitussa mallin {role}-sarakkeessa."
        else:
            status = "review"
            reason = f"Sarakkeessa on {count} puuttuvaa arvoa; arvioi jakauma ja käsittelytapa."
    elif metric_key == "duplicate_rows":
        count = int(value or 0)
        if count > 0:
            status = "review"
            reason = f"Löytyi {count} täsmällistä duplikaattiriviä; varmista, ovatko ne virheitä vai oikeita toistuvia tapahtumia."
        else:
            reason = "Täsmällisiä duplikaattirivejä ei havaittu."
    elif metric_key == "constant_feature" and bool(value):
        if context.get("role") == "feature":
            status = "potential_issue"
            reason = "Tämä sarake on nykyisessä aineistossa vakio eikä erottele rivejä mallipiirteenä."
        else:
            status = "review"
            reason = "Sarake on nykyisessä aineistossa vakio; tarkista, onko tämä odotettua."
    elif metric_key == "potential_identifier" and bool(value):
        status = "review"
        reason = "Heuristiikka liputti tunniste-ehdokkaan; varmista sarakkeen merkitys ennen mallikäyttöä."
    elif metric_key == "quality_score":
        reason = f"Pistemäärä {value} kuvaa vain määritettyjä laatudimensioita eikä takaa mallin suorituskykyä tai yleistymistä."
    elif metric_key == "cardinality":
        count = int(value or 0)
        threshold = context.get("review_threshold")
        if threshold is not None and count >= int(threshold):
            status = "review"
            reason = f"Kardinaliteetti {count} saavuttaa käyttäjän valitseman {int(threshold)} luokan tarkastelurajan; tämä ei ole universaali laatukynnys."
        else:
            reason = f"Kardinaliteetti on {count}; tulkinta riippuu sarakkeen merkityksestä, otoksesta ja koodauksesta."
    elif metric_key == "infinite_count":
        if float(value) > 0:
            status = "review"
            reason = f"Äärettömiä arvoja havaittiin {float(value):g}; ne eroavat NaN-puuttuvista ja voivat rikkoa laskennan."
    elif metric_key == "unique_percent":
        threshold = context.get("review_threshold")
        if threshold is not None and float(value) >= float(threshold):
            status = "review"
            reason = f"Uniikkien arvojen osuus {float(value):g}% saavuttaa käyttäjän tarkastelurajan {float(threshold):g}%; tunniste ei silti ole varma päätelmä."
    elif metric_key == "similarity_score":
        threshold = context.get("review_threshold")
        if threshold is not None and float(value) >= float(threshold):
            status = "review"
            reason = f"Pistemäärä {float(value):g} ylittää käyttäjän tarkastelurajan {float(threshold):g}; se ei silti ole todennäköisyys semanttisesta vastaavuudesta."
        else:
            reason = "Pistemäärä ei ole kalibroitu todennäköisyys; tarkista merkkijonot ja merkitys ennen hyväksyntää."
    elif metric_key == "schema_consistency" and isinstance(value, dict):
        missing = value.get("missing_columns", [])
        mismatches = value.get("dtype_mismatches", [])
        unexpected = value.get("unexpected_columns", [])
        if missing or mismatches:
            status = "potential_issue"
            reason = f"Skeemassa on {len(missing)} puuttuvaa saraketta ja {len(mismatches)} tyyppiperhe-eroa."
        elif unexpected:
            status = "review"
            reason = f"Holdoutissa on {len(unexpected)} ylimääräistä saraketta; varmista säilytys- tai hylkäyskäytäntö."
        else:
            reason = "Valitut sarakenimet ja tyyppiperheet vastaavat toisiaan; semanttista yhteensopivuutta ei silti todisteta."
    elif metric_key in {"skewness", "outlier_count", "outlier_percent", "pearson", "spearman", "kendall", "class_imbalance"}:
        threshold = context.get("review_threshold")
        if threshold is not None and value is not None:
            numeric_value = float(value)
            tested_value = abs(numeric_value) if metric_key in {"skewness", "pearson", "spearman", "kendall"} else numeric_value
            if tested_value >= float(threshold):
                status = "review"
                reason = f"Arvo {numeric_value:g} ylittää käyttäjän valitseman tarkastelurajan {float(threshold):g}; raja ei ole yleispätevä laatukynnys."
            else:
                reason = f"Arvo {numeric_value:g} alittaa käyttäjän valitseman tarkastelurajan {float(threshold):g}; se ei osoita, että piirre olisi ongelmaton."
        else:
            reason = "Tälle mittarille ei ole oletusrajaa. Arvioi arvo jakauman, menetelmän ja käyttötarkoituksen yhteydessä."
    elif metric_key == "std" and value is not None and float(value) == 0 and context.get("role") == "feature":
        status = "potential_issue"
        reason = "Hajonta on nolla nykyisessä aineistossa; piirre ei erottele havaintoja tässä otoksessa."

    return {"status": status, "label": STATUS_LABELS[status], "reason": reason}


def render_metric_explanation_panel(
    metric_keys: list[str],
    *,
    key_prefix: str,
    values: dict[str, Any] | None = None,
    contexts: dict[str, dict[str, Any]] | None = None,
) -> None:
    """Render compact, on-demand explanations and any explicitly contextual status."""
    available = [key for key in metric_keys if key in METRIC_EXPLANATIONS]
    if not available:
        return
    values, contexts = values or {}, contexts or {}
    with st.popover("Mitä mittarit tarkoittavat?", width="stretch"):
        selected = st.selectbox(
            "Valitse mittari",
            available,
            format_func=lambda key: METRIC_EXPLANATIONS[key]["name"],
            key=f"{key_prefix}_metric_help",
        )
        explanation = explain_metric(selected)
        for title, field in (
            ("Mitä mittaa", "definition"),
            ("Laskenta", "calculation"),
            ("Tulkinta", "interpretation"),
            ("Mahdolliset huomiot", "potential_concerns"),
            ("Merkitys koneoppimiselle", "ml_relevance"),
            ("Mahdollisia toimia", "suggested_actions"),
        ):
            st.markdown(f"**{title}.** {explanation[field]}")
        if selected in values:
            interpretation = interpret_metric(selected, values[selected], contexts.get(selected))
            st.caption(f"Tila: {interpretation['label']} — {interpretation['reason']}")
