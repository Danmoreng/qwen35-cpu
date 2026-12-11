"""Generate the synthetic German and tool-routing portion of Native Q4 calibration."""
from collections import defaultdict
from itertools import chain
import random


SEED = 20261211
CITIES = ('Köln', 'Hannover', 'Freiburg', 'Lübeck', 'Schwerin', 'Ulm', 'Leipzig', 'Münster')
BOOKS = (
    'Der Mühlbach', 'Vom Fluss zur See', 'Maiwind', 'Blaue Wege',
    'Ein Haus im Wald', 'Das alte Tor', 'Zur Insel', 'Nebenan',
)

# Each eight-request block has the same domain mix.
BLOCK = (('guest_de', 2), ('capacity_de', 1), ('tools_de', 2), ('courses_de', 1), ('tools_en', 2))

# Each intent has a description and four guest messages.
INTENTS = {
    'Anreise': (
        'Fragen zu Check-in und Erreichbarkeit',
        (
            'Darf ich schon mittags ins Zimmer?',
            'Der Zug verspätet sich. Ist um 23 Uhr noch jemand da?',
            'Wie komme ich vom Bahnhof zum Hotel?',
            'Gibt es einen Schlüsselautomaten für späte Gäste?',
        ),
    ),
    'Frühstück': (
        'Angebot und Zeiten beim Frühstück',
        (
            'Gibt es morgens auch glutenfreie Brötchen?',
            'Kann ich sonntags noch um elf frühstücken?',
            'Kostet das Frühstück für Kinder extra?',
            'Muss ich den Frühstückstisch reservieren?',
        ),
    ),
    'Fundsache': (
        'Im Hotel zurückgelassene Gegenstände',
        (
            'Ist im Zimmer ein roter Schal liegen geblieben?',
            'Vermisse seit meiner Abreise die Brille.',
            'Hat jemand meine Kopfhörer abgegeben?',
            'Ich habe meinen Regenschirm im Foyer vergessen.',
        ),
    ),
    'Stornierung': (
        'Aufenthalt vollständig absagen',
        (
            'Ich muss die ganze Reise leider absagen.',
            'Bitte die Reservierung komplett aufheben.',
            'Wie hoch sind die Gebühren, wenn wir gar nicht kommen?',
            'Bis wann kann ich kostenfrei stornieren?',
        ),
    ),
    'Umbuchung': (
        'Bestehende Reisedaten ändern',
        (
            'Kann ich einen Tag länger bleiben?',
            'Wir würden gern erst nächste Woche kommen.',
            'Bitte meine Reservierung um zwei Nächte verkürzen.',
            'Wir kommen am Mittwoch statt am Dienstag. Geht das?',
        ),
    ),
    'Parken': (
        'Abstellplatz für ein Fahrzeug',
        (
            'Kann ich eine Garage dazubuchen?',
            'Passt mein Wohnmobil auf den Hof?',
            'Gibt es einen überdachten Stellplatz fürs Motorrad?',
            'Wo kann unser Reisebus stehen?',
        ),
    ),
    'Rechnung': (
        'Beleg anfordern oder korrigieren',
        (
            'Auf dem Beleg fehlt die Firmenanschrift.',
            'Könnt ihr mir die Rechnung als PDF schicken?',
            'Ich brauche eine getrennte Abrechnung für die Übernachtung.',
            'Die Umsatzsteuer ist auf meinem Beleg falsch ausgewiesen.',
        ),
    ),
    'Zimmer': (
        'Ausstattung der Unterkunft',
        (
            'Gibt es eine Badewanne?',
            'Haben die Einzelzimmer einen Balkon?',
            'Ich bräuchte noch ein Kinderbett.',
            'Steht im Zimmer ein Wasserkocher bereit?',
        ),
    ),
}

# Each tool has a description followed by German/English requests in this order:
# two complete calls, missing information, a direct answer, an unsupported action.
TOOLS = {
    'forecast': (
        'Local forecast by city and date',
        (
            ('Wie wird das Wetter am {date} in {city}?',
             'Will it rain in {city} on {date}?'),
            ('Brauche ich in {city} am {date} einen Schirm?',
             'Check the forecast for {city} on {date}.'),
            ('Wie wird das Wetter am {date}?',
             'Will it be sunny on {date}?'),
            ('Was bedeutet Niederschlag?',
             'What is precipitation?'),
            ('Bestell mir ein Taxi nach {city}.',
             'Book a taxi to {city}.'),
        ),
    ),
    'parcel': (
        'Track parcel by tracking code',
        (
            ('Wo ist das Paket {code}?',
             'Locate parcel {code}.'),
            ('Ist die Sendung {code} schon da?',
             'Has shipment {code} arrived yet?'),
            ('Wo steckt mein Paket aus {city}?',
             'Where is my delivery from {city}?'),
            ('Was ist eine Paketnummer?',
             'Explain what a tracking code is.'),
            ('Leite Paket {code} nach {city} um.',
             'Redirect parcel {code} to {city}.'),
        ),
    ),
    'inventory': (
        'Look up stock by SKU and branch city',
        (
            ('Habt ihr Artikel {code} in {city} vorrätig?',
             'Check stock for SKU {code} in {city}.'),
            ('Wie viele Stück von {code} liegen in {city}?',
             'Any units left for {code} in {city}?'),
            ('Ist Artikel {code} vorrätig?',
             'Is SKU {code} in stock?'),
            ('Wofür steht SKU?',
             'What does SKU mean?'),
            ('Bestell mir dreimal {code}.',
             'Buy three units of {code}.'),
        ),
    ),
    'trains': (
        'Departures by origin, destination and date',
        (
            ('Wann fährt am {date} ein Zug von {city} nach Bonn?',
             'Find trains from {city} to Bonn on {date}.'),
            ('Gibt es am {date} eine frühe Bahn von Bonn nach {city}?',
             'Any early departures from Bonn to {city} on {date}?'),
            ('Wann fährt ein Zug nach {city}?',
             'Any trains to {city}?'),
            ('Was ist ein Nachtzug?',
             'Describe a sleeper train.'),
            ('Reserviere einen Sitzplatz von {city} nach Bonn.',
             'Reserve a seat from {city} to Bonn.'),
        ),
    ),
    'library': (
        'Search library catalog by title',
        (
            ('Führt die Bibliothek das Buch „{book}“?',
             'Look up “{book}” in the library catalog.'),
            ('Gibt es dort das Buch „{book}“?',
             'Does the library have “{book}”?'),
            ('Finde das Buch, das ich in {city} gesehen habe.',
             'Find the book I saw in {city}.'),
            ('Was ist ein Taschenbuch?',
             'Define paperback.'),
            ('Verlängere die Leihfrist für „{book}“.',
             'Renew my copy of “{book}”.'),
        ),
    ),
    'calendar': (
        'List existing calendar appointments by date',
        (
            ('Was steht am {date} in meinem Kalender?',
             'List my appointments on {date}.'),
            ('Habe ich am {date} Termine?',
             'Am I free on {date}?'),
            ('Welche Termine habe ich in {city}?',
             'Which appointments do I have in {city}?'),
            ('Wie viele Tage hat eine Woche?',
             'How many days are in a week?'),
            ('Lösche alle Termine am {date}.',
             'Delete all events for {date}.'),
        ),
    ),
    'opening_hours': (
        'Store hours by city and date',
        (
            ('Wie lange hat der Laden in {city} am {date} auf?',
             'When does the {city} shop close on {date}?'),
            ('Ist die Filiale in {city} am {date} offen?',
             'Is the {city} store open on {date}?'),
            ('Wann macht die Filiale am {date} auf?',
             'When does the shop open on {date}?'),
            ('Was bedeutet Ladenschluss?',
             'What are business hours?'),
            ('Ruf die Filiale in {city} an.',
             'Call the branch in {city}.'),
        ),
    ),
    'invoice_pdf': (
        'Retrieve a PDF by invoice number',
        (
            ('Lade die Rechnung {code} als PDF.',
             'Get invoice PDF {code}.'),
            ('Zeig mir den Rechnungsbeleg {code}.',
             'Show me invoice {code}.'),
            ('Ich brauche die Rechnung vom {date}.',
             'I need my bill from {date}.'),
            ('Was ist eine Rechnungsnummer?',
             'Explain invoice numbers.'),
            ('Korrigiere das Datum der Rechnung {code}.',
             'Correct the date on invoice {code}.'),
        ),
    ),
}


def options(rng, pool, target, count, required=()):
    """Keep the target and required actions, then sample and shuffle distractors."""
    keys = list(dict.fromkeys([target, *required]))
    keys.extend(rng.sample([key for key in pool if key not in keys], count - len(keys)))
    rng.shuffle(keys)
    return {key: pool[key] for key in keys}


def german_requests(rng):
    pool = {key: description for key, (description, _) in INTENTS.items()}
    for key, (_, messages) in INTENTS.items():
        for i, city in enumerate(CITIES):
            message = messages[i % 4]
            if i < 4:
                state = {'Standort': city, 'Nachricht': message}
            else:
                state = f'Hallo an das Hotelteam in {city}! {message} Vielen Dank im Voraus.'
            instructions = rng.choice([
                'Welches Anliegen hat der Gast?',
                'Ordne die Anfrage der passenden Kategorie zu.',
                'Welches Thema sollte der Empfang bearbeiten?',
            ])
            criteria = options(rng, pool, key, [3, 5, 6, 8][i % 4])
            yield 'guest_de', state, dict(type='choice', instructions=instructions, criteria=criteria), key

    courses = ['Backen', 'Nähen', 'Theater', 'Malen', 'Töpfern', 'Tanzen', 'Singen', 'Fotografie']
    for i in range(32):
        places = rng.randint(2, 20)
        used = rng.randint(0, places)
        group = rng.randint(1, places)
        state = {
            'Kursort': CITIES[i % 8],
            'Termin': f'{1 + i % 28}. April',
            'Plätze insgesamt': places,
            'schon vergeben': used,
            'zusätzliche Anmeldungen': group,
        }
        question = dict(type='noul', instructions='Können alle neu angemeldeten Personen ohne Warteliste teilnehmen?')
        yield 'capacity_de', state, question, used + group <= places

        names = rng.sample(courses, 4)
        amounts = [rng.randint(0, group - 1) if j < i % 5 else rng.randint(group, 30) for j in range(4)]
        rng.shuffle(amounts)
        state = {'Freie Plätze': dict(zip(names, amounts)), 'Gruppengröße': group}
        question = dict(type='score',
                        instructions='Für wie viele Kurse gibt es genug Plätze für die gesamte Gruppe?',
                        criteria=['kein Kurs', 'ein Kurs', 'zwei Kurse', 'drei Kurse', 'vier Kurse'])
        yield 'courses_de', state, question, sum(x >= group for x in amounts)


def tool_requests(rng):
    extra = {
        'clarify': 'Missing required argument. Ask for details.',
        'answer': 'Respond directly without a tool.',
        'unsupported': 'Requested action is unavailable.',
    }
    pool = {key: description for key, (description, _) in TOOLS.items()} | extra
    instructions = (
        'Welche Aktion passt zur Anfrage? Alle genannten Parameter sind Pflicht. Ergänze keine fehlenden Werte.',
        'Select the next action. All listed parameters are required. Do not infer missing values.',
    )
    for language, domain in enumerate(('tools_de', 'tools_en')):
        for key, (_, templates) in TOOLS.items():
            for i, kind in enumerate((0, 1, 0, 1, 2, 2, 3, 4)):
                target = (key, key, 'clarify', 'answer', 'unsupported')[kind]
                text = templates[kind][language].format(
                    code=f'FX-{rng.randrange(10000, 99999)}', city=CITIES[i], book=BOOKS[i], date=f'2027-04-{1 + i:02d}')
                state = text if i % 2 else {'messages': [{'role': 'user', 'content': text}]}
                criteria = options(rng, pool, target, rng.choice([5, 6, 8, 11]), [key, *extra])
                yield domain, state, dict(type='choice', instructions=instructions[language], criteria=criteria), target


def generate(adapter, tokenizer):
    rng = random.Random(SEED)
    groups = defaultdict(list)
    for domain, state, question, label in chain(german_requests(rng), tool_requests(rng)):
        state = adapter.render_state(state)
        ids, rendered = adapter.encode(tokenizer, state, question)
        rows = groups[domain]
        source = f'synthetic/{domain}/{len(rows)}'
        if label not in rendered['names'] or not 0 < len(ids) <= 2048:
            raise ValueError(f'Invalid synthetic request {source}')
        rows.append(dict(source_id=source, domain=domain, state=state, question=question, label=label,
                         license='CC0-1.0 (locally generated)', tokens=ids, rendered=rendered, token_count=len(ids)))

    counts = {key: len(rows) for key, rows in groups.items()}
    if counts != {domain: 32 * count for domain, count in BLOCK}:
        raise ValueError(f'Unexpected group counts {counts}')
    # Preserve generation order for the RNG, then interleave domains for prefix sampling.
    for rows in groups.values():
        rng.shuffle(rows)
    ordered = []
    for i in range(32):
        for domain, count in BLOCK:
            ordered.extend(groups[domain][i * count:(i + 1) * count])
    if len({tuple(row['tokens']) for row in ordered}) != len(ordered):
        raise ValueError('Duplicate synthetic prompt')
    return ordered, counts
