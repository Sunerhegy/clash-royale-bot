<p align="center">
  <img src=".sunerhegy/banner.svg" alt="Clash Royale Bot" width="100%" />
</p>

<p align="center"><samp>Windows 10/11 · Python 3.12 · MuMu Player 12 · NVIDIA-GPU · MIT · 100% vibe coded</samp></p>
<p align="center"><samp><a href="README.md">English</a> · <b>Deutsch</b></samp></p>

Ein Bot für Clash Royale auf MuMu Player. Er spielt Ladder-Kämpfe und den Modus Merge Tactics (im deutschen Spiel „Kombotaktiken“). Jeder Account bekommt seinen eigenen Modus: Ladder, Merge oder aus. Den Modus stellst du im [Bot Control Center](https://github.com/Sunerhegy/bot-control-center) um, er gilt ab dem nächsten Spiel, ohne Neustart. Fehlt das Dashboard, richtet der Installer es zuerst ein.

> [!NOTE]
> Dieses Projekt steht in keiner Verbindung zu Supercell und wird von Supercell weder unterstützt noch gesponsert. Clash Royale ist eine Marke von Supercell. Ein Spiel zu automatisieren kann gegen dessen Nutzungsbedingungen verstoßen und zu Kontosperren führen. Nutzung auf eigenes Risiko.

## Was er kann

- **Ladder.** Spielt Ranglistenspiele mit einem Deck aus der Konfiguration. Er liest Handkarten, Elixier, Turm-HP und die Truppen auf dem Feld und wählt dann Karte und Feld.
- **Merge Tactics.** Spielt Merge Tactics (Saison 12): kauft, vereinigt, stellt auf und tauscht Einheiten, verkauft für Elixier und holt die Aufgaben-Belohnungen des Herrschers ab. Ein Planer bewertet vor jedem Kauf die ganze Lage, und der Bot lernt nach jedem Spiel dazu.
- **Ein Modus je Account.** `ladder`, `merge` oder `off`, eingestellt in `config.local.json` oder im Dashboard. Accounts mit `protected` spielen nie Ladder, egal welcher Modus eingestellt ist.
- **Clan-Krieg.** Spielt die freien Kriegskämpfe an einer sicheren Stelle in der Lobby. Ein Knopf im Dashboard spielt alle Accounts nacheinander und schließt danach das Spiel. Standardmäßig aus.
- **Kartenanfragen.** Fordert im Clan-Chat eine Karte an, wenn das Spiel es erlaubt. Standardmäßig aus.
- **Gratis-Belohnungen.** Holt Belohnungen aus Pass Royale, Kronen, Events und Pokalpfad zwischen zwei Merge-Spielen ab. Wahl-Belohnungen bleiben für dich liegen. Ist das Inventar voll, macht das Spiel aus dem Rest Gems. Standardmäßig aus, mit Schalter je Account.
- **Steuerung im Dashboard.** Start und Stopp, Livebild, Log, Ablaufgrafik, Verlauf und alle Einstellungen je Account.
- **Gibt nie etwas aus.** Der Code hat keine Kauflogik: keine Gems, kein Shop, keine Angebote. Nichts startet, bevor du auf Start drückst.

## So funktioniert er

Der Bot liest den Emulator-Bildschirm, erkennt, auf welcher Seite er ist, entscheidet und tippt. Im Spiel kommt das Bild direkt aus dem MuMu-Renderer, Menüs und Lobby laufen über `adb screencap`.

### Was er sieht

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset=".sunerhegy/sees-de.svg" />
    <img src=".sunerhegy/sees-de-light.svg" alt="Zwei stilisierte Bildschirme mit nummerierten Punkten. Ladder: Bildschirm, Truppen, Turm-Leben, Handkarten, Elixier, gewähltes Feld. Merge Tactics: Modus-Symbol, Phase, Runde und Leben, eigene Einheiten mit Sternen, Laden mit Kosten, Elixier" width="100%" />
  </picture>
</p>

| | Ladder | Merge Tactics |
|:--|:--|:--|
| Hand / Laden | 4 Handkarten per Vorlagenvergleich mit Bildern deines Decks | Ladenkarten und ihre Kosten per Vorlagenvergleich |
| Ressourcen | Elixier aus dem Anteil rosa Pixel im Elixierbalken | Elixier-Ziffern per Vorlagenvergleich |
| Feld | Truppen und Türme über den KataCR-Detektor (zwei YOLO-Modelle) | eigene Einheiten an ihren blauen Lebensbalken, Sterne am Symbol neben dem Balken |
| Zahlen | Turm-HP mit EasyOCR in festen Bereichen über jedem Turm | Teamgröße, Leben und Runde aus Ziffernvorlagen |
| Seite | Lobby, Gegnersuche, Kampf, Ergebnis und Dialoge an kleinen UI-Ausschnitten | Modus-Symbol, Infofenster, Aufstell- und Kampfphase |

### Ein Zug Schritt für Schritt

**Ladder**

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset=".sunerhegy/turn-ladder-de.svg" />
    <img src=".sunerhegy/turn-ladder-de-light.svg" alt="Ein Ladder-Zug in sieben Schritten: Bild holen, Spielfeld lesen, Gefahren erkennen, Karte wählen, Feld wählen, tippen und prüfen, lernen" width="100%" />
  </picture>
</p>

<details><summary>Als Text</summary>

1. Neuestes Bild holen. Der Detektor läuft in einem eigenen Thread, die Schleife liest immer das letzte fertige Ergebnis (74 ms auf der GPU, etwa 1,4 s auf der CPU).
2. Handkarten, Elixier und Turm-HP lesen.
3. Gefahren suchen: Gebäudejäger, Schwärme, Lufteinheiten nahe den eigenen Türmen.
4. Die billigste Karte wählen, die die Gefahr kontert, oder mit einem Tank angreifen, wenn nichts kommt.
5. Das Feld nach Regeln je Kartentyp wählen (Gebäude mittig vor den eigenen Turm, Zauber dorthin, wo sie die meisten Gegner treffen).
6. Tippen und prüfen, ob die Karte die Hand verlassen hat und das Elixier gesunken ist.
7. Nach dem Spiel das Ergebnis lesen und das Policy-Netz anpassen (REINFORCE, +1 Sieg, −1 Niederlage).

</details>

**Merge Tactics**

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset=".sunerhegy/turn-merge-de.svg" />
    <img src=".sunerhegy/turn-merge-de-light.svg" alt="Eine Merge-Tactics-Runde in sieben Schritten: Runde lesen, Feld füllen, Gegenstände nutzen, tauschen, kaufen, aufstellen, lernen" width="100%" />
  </picture>
</p>

<details><summary>Als Text</summary>

1. Runde, Elixier, Leben und Teamgröße lesen.
2. Kugeln einsammeln, dann Einheiten von der Bank aufs Feld ziehen, solange Platz ist.
3. Gegenstände nach ihrer Wirkung verteilen.
4. Eine stärkere Bank-Einheit gegen die schwächste Einheit auf dem Feld tauschen.
5. Kaufen, was die ganze Lage am meisten verbessert: Sterne, aktive Eigenschaften, Paare, die noch vereinigt werden können, und das übrige Elixier. Was am wenigsten hilft, wird dafür verkauft.
6. Vor dem Kampf in Reihen aufstellen: Nahkämpfer vorn, Fernkämpfer dahinter.
7. Nach dem Spiel die Platzierung speichern und Einheitswerte und Strategieparameter anpassen.

</details>

### Technik

| Teil | Technik |
|:--|:--|
| Bild | MuMu `external_renderer_ipc` über Shared Memory (etwa 60 ms je Bild), sonst `adb screencap` (1,4–3,4 s unter Last) |
| Erkennung | OpenCV-Vorlagenvergleich, Farbmasken, Ultralytics YOLO mit den KataCR-Gewichten |
| Text | EasyOCR für Turm-HP und Pokale |
| Ladder-Entscheidung | Konterregeln (Gebäude gegen Gebäudejäger, Flächenschaden gegen Schwärme, Luftabwehr gegen Luft) und ein kleines Policy-Netz, trainiert mit REINFORCE |
| Merge-Entscheidung | Planer, der jeden möglichen Kauf und Verkauf in der aktuellen Lage bewertet, Thompson Sampling je Strategieparameter, bayessche Einheitswerte, Ridge-Regression von Kauf- und Verkaufsaktionen gegen verlorene Leben |
| Eingabe | ADB-Tippen und -Wischen; in Merge-Runden direkte Berührung über die MuMu-Schnittstelle (etwa 30 ms je Tipp). Ein Android-Nutzer je Account in einer gemeinsamen MuMu-Instanz |
| Last | Erkennung pausiert außerhalb von Kämpfen, über einer eingestellten CPU/GPU-Last bremst der Bot (höchstens 80 %) |

## Installation

1. Neueste [Release](../../releases/latest) herunterladen (oder *Code → Download ZIP*) und entpacken.
2. Die MuMu-Instanz des Spiels starten, dann `Install.bat` doppelklicken. Der Installer fragt nach deinen Accounts (Name, MuMu-Instanz, Android-Nutzer, Modus, Deck bei Ladder-Accounts), lässt dich das Spiel aus den installierten Apps der Instanz wählen und bietet an, die Truppenerkennung herunterzuladen.
3. Je Ladder-Account einmal die Handkarten aufnehmen (siehe [Ladder-Deck einrichten](#ladder-deck-einrichten)). Dann Bot Control Center öffnen, die Kachel Card Arena und einen Account wählen und **Start** drücken.

**Voraussetzungen:** Windows 10/11, [Python](https://www.python.org) 3.11–3.13 (der Installer bietet 3.12 über `winget` an), MuMu Player 12 mit einer Instanz im Hochformat 9:16, das Spiel installiert und auf Deutsch gestellt, eine NVIDIA-GPU mit CUDA-12-Treiber (der Detektor läuft auch auf der CPU, aber langsam). Die erste Installation lädt etwa 3 GB Python-Pakete (PyTorch).

Der Installer prüft das Dashboard (ab 1.0.0) und installiert es bei Bedarf: aus einem Ordner `Dashboard` neben diesem, sonst als Download von GitHub. Er kopiert den Bot nach `<Dashboard>\bots\card-arena`, legt eine eigene Python-Umgebung an und meldet den Bot an. Ein erneuter Lauf aktualisiert den Code und behält `config.local.json`, den Detektor und alles Gelernte. `Uninstall.bat` entfernt den Bot und sichert `config.local.json` daneben als `config.local.backup.json`; mit `-VaultLoeschen` werden auch seine Daten im Vault gelöscht.

Die Truppenerkennung ist nicht Teil dieses Repos. Später nachladen:

```powershell
.venv\Scripts\python.exe installer\download_models.py
```

## Ladder-Deck einrichten

Die Ladder-Engine erkennt Handkarten durch Vergleich mit kleinen Bildern deiner eigenen Karten und braucht die Elixierkosten jeder Deckkarte.

1. Deine 8 Karten in `accounts[].ladder.deck` eintragen (der Installer fragt danach). Namen klein mit Unterstrich, Evolutionen enden auf `_evo`: `hog_rider`, `the_log`, `skeletons_evo`.
2. Die Kosten von etwa 100 gängigen Karten sind eingebaut. Für andere Karten `"card_costs": {"kartenname": 4}` im Abschnitt `ladder` des Accounts ergänzen, sonst spielt der Bot sie nie.
3. Auf dem Account ein Trainingsspiel oder Freundschaftsspiel starten und im Bot-Ordner (`<Dashboard>\bots\card-arena`) das Aufnahme-Werkzeug starten:

```powershell
.venv\Scripts\python.exe installer\capture_cards.py --account account-1
```

Es holt ein Bild wie der Bot, schneidet die 4 Handkarten aus und fragt, welche Deckkarte in jedem Platz liegt. Mit neuen Händen wiederholen, bis es alle 8 Karten meldet. Es liest nur den Bildschirm. Nach einem Deckwechsel erneut starten.

Der Merge-Modus braucht keine Einrichtung, seine Einheitenbilder liegen im Repo.

## Benutzung

1. Im Dashboard einen Account wählen und **Start** drücken. Der Bot öffnet das Spiel im Android-Nutzer dieses Accounts und spielt dessen Modus.
2. **Stopp** beendet den Bot und schließt das Spiel im Android-Nutzer dieses Accounts.
3. Modus wechseln unter *Einstellungen → Allgemein → Modus*. Der Bot übernimmt ihn vor dem nächsten Spiel.

## Konfiguration

Die Accounts stehen in `config.local.json` neben `main.py` (Git ignoriert die Datei, `config.example.json` zeigt das Format):

| Schlüssel | Standard | Bedeutung |
|:--|:--|:--|
| `app_package` | fragt der Installer | Android-Paketname des Spiels |
| `app_activity` | aus dem Emulator gelesen | Start-Activity |
| `emulator.mumu_path` | sucht der Installer | Ordner von MuMu Player |
| `emulator.excluded_instances` | `[]` | Instanzen, die der Bot nie anfasst |
| `notify.ntfy_topic` | leer | eigenes [ntfy](https://ntfy.sh)-Thema für Pushes, leer = aus |
| `accounts[].mode` | fragt der Installer | `ladder`, `merge` oder `off` |
| `accounts[].protected` | `true` bei Merge | auf diesem Account nie Ladder |
| `accounts[].emulator` | fragt der Installer | MuMu-Instanz, Android-Nutzer, ADB-Adresse |
| `accounts[].request_card` | leer | Karte für Anfragen im Clan-Chat (`hog_rider`, `goblin_gang` oder `heal_spirit`; andere Karten brauchen ein Bild in `runtime/data/card_templates/clan/`) |
| `accounts[].ladder.deck` | fragt der Installer | deine 8 Deckkarten |
| `accounts[].ladder.card_costs` | `{}` | Elixierkosten für Karten, die in der eingebauten Tabelle fehlen |
| `accounts[].ladder.trophy_goal` / `trophy_floor` | `0` | am Ziel aufhören, unter der Untergrenze pausieren (0 = aus) |
| `accounts[].merge.hero` | leer | dein Held im Merge-Modus; nur `spirit_empress` ändert das Verhalten (+1 Elixier je Vereinigung) |
| `accounts[].merge.unit_levels` | `{}` | deine Kartenstufen, z. B. `{"Ritter": 9, "Riese": 11}`; höhere Stufen wertet der Planer etwas besser |

Im Dashboard unter **Custom**:

| Einstellung | Standard | Bedeutung |
|:--|:--|:--|
| `allgemein.modus` | aus der Konfiguration | überschreibt den Modus des Accounts |
| `allgemein.reihenfolge` | Anfragen, Clan-Krieg, Ladder, Merge | Reihenfolge der Module; das erste fällige läuft |
| `allgemein.lastgrenze` | `80` | CPU/GPU-Last in Prozent, ab der der Bot bremst (höchstens 80) |
| `clan_war.aktiv` | `false` | freie Clan-Kriegskämpfe spielen |
| `requests.aktiv` | `false` | Karten anfordern |
| `rewards.aktiv` | `false` | Gratis-Belohnungen zwischen zwei Merge-Spielen abholen; ab Bot Control Center 1.3.0 auch als Schalter im Kopf der Account-Seite |
| `training.ergebnis_training` | `true` | Ladder-Policy nach jedem Spiel anpassen |

## Aufbau

```text
card-arena-bot/
├─ main.py          Einstieg (Bot-Lauf, --publish, --discover, --dry-run, --aktion clankrieg)
├─ publish.py       erzeugt Manifest, Einstellungsschema und Presets fürs Dashboard
├─ core/            gemeinsame Teile: Accounts und Modi, Gerät, Ablauf, Laufzeit, Clan-Krieg-Lauf
├─ modules/         eine Datei je Modus: ladder, merge, clan_war, requests, rewards, training
├─ engine/ladder/   Ladder-Engine: Bild, Erkennung, Detektor, Taktik, Policy-Netz
├─ engine/merge/    Merge-Engine: Feldmodell, Laden, Lernmodell, schnelles Bild
├─ discovery/       findet Accounts im Emulator (nur lesen)
├─ runtime/         Erkennungsvorlagen; Modelle und Gelerntes entstehen hier
├─ obsidian/        Vorlagen für den Dashboard-Vault
├─ installer/       install.ps1, uninstall.ps1, setup_config.py, capture_cards.py, download_models.py
└─ Install.bat
```

Der Bot liest die Bildschirmtexte bisher auf Deutsch, deshalb muss das Spiel auf Deutsch laufen.

## Danke

- [KataCR](https://github.com/wty-yy/KataCR) von wty-yy, Gewichte und Klassenliste des Truppen- und Turmdetektors (MIT, siehe [third_party/KataCR-LICENSE](third_party/KataCR-LICENSE)); lädt der Installer, nicht enthalten
- CRBAB, ein MIT-lizenzierter Open-Source-Bot für dasselbe Spiel: mehrere Platzierungskonstanten in `engine/ladder/placement.py` stammen daraus
- [Ultralytics YOLO](https://github.com/ultralytics/ultralytics) (AGPL-3.0, aus PyPI installiert, nicht enthalten), [PyTorch](https://pytorch.org) (BSD-3-Clause), [EasyOCR](https://github.com/JaidedAI/EasyOCR) (Apache-2.0)
- [OpenCV](https://opencv.org) (Apache-2.0), [NumPy](https://numpy.org) (BSD), [Pillow](https://python-pillow.org) (MIT-CMU), [adbutils](https://github.com/openatx/adbutils) (MIT), [PyYAML](https://pyyaml.org) (MIT)
- MuMu Player von NetEase, der Emulator (nicht enthalten)

## Lizenz

MIT © 2026 Sunerhegy, siehe [LICENSE](LICENSE).

<p align="center"><sub><a href="https://github.com/Sunerhegy">Sunerhegy</a> · Don't play. Manage your games.</sub></p>
