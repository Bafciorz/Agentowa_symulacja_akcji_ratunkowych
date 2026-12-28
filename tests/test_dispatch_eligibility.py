"""
Testy jednostkowe i integracyjne Fazy 3:
- `DispatchEligibilityEvaluator`: tryb abstrakcyjny `base is None`, odrzucenie energetyczne
  (`REJECT_INSUFFICIENT_ENERGY`), próg zysku 5.0 min dla `FIRST_RESPONDER` vs `SKIP_KEEP_RETURNING_NO_EQUIPMENT`,
- równoległe dysponowanie `FIRST_RESPONDER` (ze szlaku bez AED) + `EQUIPMENT_SUPPORT` (z bazy z AED)
  wraz z barierą `equipment_ready_event` i poborem energii wczesnej RKO,
- zakaz wywłaszczania patrolu w nieprzerywalnym stanie `EVACUATING`,
- poprawka `M1` (`arrival_events` rozszerzane do pełnego składu i przycinane przy wywłaszczeniu przed przybyciem).
"""

import pytest
import simpy

from src.core import (
    CandidateDispatchDecision,
    DispatchEligibilityEvaluator,
    Dispatcher,
    EquipmentItem,
    GOPREquipmentRequirementPolicy,
    Incident,
    MissionRole,
    PatrolPolicy,
    Priority,
    RescueBase,
    Rescuer,
    RescuerEnergyTracker,
    RescuerState,
)
from src.routing import MockRoutingService


def test_eligibility_evaluator_abstract_fleet_energy_and_first_responder_threshold():
    env = simpy.Environment()
    routing = MockRoutingService(default_edge_time=3.0)
    evaluator = DispatchEligibilityEvaluator()

    # 1. Flota bez baz (base is None) -> omija blokadę magazynową AED/noszy
    r_abstract = Rescuer(env, "R_ABS", base_node=0, routing_service=routing)
    assert evaluator.fleet_manages_equipment([r_abstract]) is False
    inc_crit = Incident("W_CRIT", target_node=4, priority=Priority.CRITICAL, incident_type="CRITICAL_CARDIAC")
    verdict_abs = evaluator.evaluate_candidate_unit(
        unit=[r_abstract],
        unit_eta_min=12.0,
        incident=inc_crit,
        fleet=[r_abstract],
        routing_service=routing,
        now_min=0.0,
    )
    assert verdict_abs.decision == CandidateDispatchDecision.DISPATCH_FULL

    # 2. Flota z bazą: zmęczony ratownik na szlaku (10% energii) zostaje odrzucony (REJECT_INSUFFICIENT_ENERGY)
    base = RescueBase("B1", "Baza 1", 49.54, 20.11, node_id=0, professionals=2, aed_units=1)
    base.reset_runtime_resources(env)
    low_tracker = RescuerEnergyTracker(initial_energy_kj=8370.0 * 0.10)
    low_tracker.mark_active_departure(0.0)
    r_tired_trail = Rescuer(env, "R_TIRED", routing_service=routing, base=base, energy_tracker=low_tracker)
    r_tired_trail.current_node = 3
    r_tired_trail.state = RescuerState.RETURNING

    r_base = Rescuer(env, "R_BASE", routing_service=routing, base=base)
    fleet = [r_tired_trail, r_base]
    assert evaluator.fleet_manages_equipment(fleet) is True

    verdict_low_e = evaluator.evaluate_candidate_unit(
        unit=[r_tired_trail],
        unit_eta_min=3.0,
        incident=inc_crit,
        fleet=fleet,
        routing_service=routing,
        now_min=0.0,
        best_equipped_base_eta_min=12.0,
    )
    assert verdict_low_e.decision == CandidateDispatchDecision.REJECT_INSUFFICIENT_ENERGY
    assert verdict_low_e.is_eligible is False

    # 3. Świeży ratownik na szlaku bez AED:
    #    - zysk 9.0 min (>= 5.0 min) -> DISPATCH_AS_FIRST_RESPONDER
    #    - zysk 3.0 min (< 5.0 min)  -> SKIP_KEEP_RETURNING_NO_EQUIPMENT
    r_fresh_trail = Rescuer(env, "R_FRESH_TRAIL", routing_service=routing, base=base)
    r_fresh_trail.current_node = 3
    r_fresh_trail.state = RescuerState.RETURNING

    v_fr = evaluator.evaluate_candidate_unit(
        unit=[r_fresh_trail],
        unit_eta_min=3.0,
        incident=inc_crit,
        fleet=[r_fresh_trail, r_base],
        routing_service=routing,
        now_min=0.0,
        best_equipped_base_eta_min=12.0,
    )
    assert v_fr.decision == CandidateDispatchDecision.DISPATCH_AS_FIRST_RESPONDER
    assert v_fr.assigned_role == MissionRole.FIRST_RESPONDER
    assert EquipmentItem.AED in v_fr.missing_equipment

    v_skip = evaluator.evaluate_candidate_unit(
        unit=[r_fresh_trail],
        unit_eta_min=9.0,
        incident=inc_crit,
        fleet=[r_fresh_trail, r_base],
        routing_service=routing,
        now_min=0.0,
        best_equipped_base_eta_min=12.0,
    )
    assert v_skip.decision == CandidateDispatchDecision.SKIP_KEEP_RETURNING_NO_EQUIPMENT
    assert v_skip.is_eligible is False


def test_simpy_first_responder_and_equipment_support_coordination():
    """
    Ratownik wracający ze szlaku (węzeł 5, brak AED) ma 3 min do incydentu CRITICAL w węźle 6,
    podczas gdy zespół z bazy (węzeł 0, ma AED) ma 18 min (zysk = 15 min >= 5 min).
    Dispatcher wysyła obu: FIRST_RESPONDER dociera w t=3, prowadzi RKO czekając na equipment_ready_event,
    EQUIPMENT_SUPPORT dociera z AED w t=18, odblokowuje akcję i razem kończą leczenie + ewakuację.
    """
    env = simpy.Environment()
    routing = MockRoutingService(default_edge_time=3.0)
    base = RescueBase("B0", "Baza 0", 49.54, 20.11, node_id=0, professionals=2, aed_units=1, has_ambulance_access=True)
    base.reset_runtime_resources(env)

    r_trail = Rescuer(env, "GOPR_Trail", routing_service=routing, base=base)
    r_base = Rescuer(env, "GOPR_Base", routing_service=routing, base=base)
    disp = Dispatcher(env, [r_trail, r_base], routing_service=routing)

    # Ustawiamy r_trail w trakcie powrotu z węzła 5 bez AED
    r_trail.current_node = 5
    r_trail.state = RescuerState.RETURNING
    r_trail.process = env.process(r_trail._mission_lifecycle())

    inc_crit = Incident(
        "W_NZK",
        target_node=6,
        priority=Priority.CRITICAL,
        incident_type="CRITICAL_CARDIAC",
        required_rescuers=1,
        rescue_duration=10.0,
    )
    disp.handle_incident(inc_crit)

    assert inc_crit.rescuer_roles["GOPR_Trail"] == MissionRole.FIRST_RESPONDER
    assert inc_crit.rescuer_roles["GOPR_Base"] == MissionRole.EQUIPMENT_SUPPORT
    assert len(inc_crit.arrival_events) == 2

    # W t=5.0: FIRST_RESPONDER już na miejscu (stabilizuje, czeka na AED), EQUIPMENT_SUPPORT w drodze z AED
    env.run(until=5.0)
    assert r_trail.state == RescuerState.ON_SCENE
    assert r_base.state == RescuerState.EN_ROUTE
    assert r_base.has_aed is True
    assert inc_crit.equipment_ready_event is not None
    assert inc_crit.equipment_ready_event.triggered is False
    assert inc_crit.is_resolved is False
    energy_before_cpr_wait = r_trail.energy_tracker.current_energy_kj(5.0)

    # W t=19.0: EQUIPMENT_SUPPORT dotarł w t=18.0, odblokował equipment_ready_event; oboje pracują 10 min do t=28.0
    env.run(until=19.0)
    assert inc_crit.equipment_ready_event.triggered is True
    assert r_trail.energy_tracker.current_energy_kj(19.0) < energy_before_cpr_wait
    assert inc_crit.is_resolved is False

    # W t=28.5: akcja medyczna zakończona (is_resolved=True w t=28.0), trwa nieprzerywalna ewakuacja
    env.run(until=28.5)
    assert inc_crit.is_resolved is True
    assert inc_crit.resolved_time == pytest.approx(28.0, abs=0.1)
    assert r_trail.state == RescuerState.EVACUATING
    assert r_base.state == RescuerState.EVACUATING

    # Po zakończeniu ewakuacji do bazy 0 cały sprzęt wraca na stan
    env.run(until=100.0)
    assert inc_crit.is_evacuated is True
    assert base.available_aed == 1
    assert r_trail.state == RescuerState.IDLE and r_base.state == RescuerState.IDLE


def test_evacuating_rescuer_cannot_be_preempted_by_critical_triage():
    """Weryfikacja twardej ochrony fazy EVACUATING przed wywłaszczeniem Triage."""
    env = simpy.Environment()
    routing = MockRoutingService(default_edge_time=2.0)
    base = RescueBase("B0", "Baza 0", 49.54, 20.11, node_id=0, professionals=2, stretchers=1, has_ambulance_access=True)
    base.reset_runtime_resources(env)

    r1 = Rescuer(env, "R1", routing_service=routing, base=base)
    r2 = Rescuer(env, "R2", routing_service=routing, base=base)
    disp = Dispatcher(env, [r1, r2], routing_service=routing, patrol_policy=PatrolPolicy.gopr_pairs())

    inc_high = Incident("W_HIGH", target_node=2, priority=Priority.HIGH, incident_type="MAJOR_TRAUMA", rescue_duration=4.0)
    inc_crit = Incident("W_CRIT", target_node=1, priority=Priority.CRITICAL, incident_type="CRITICAL_CARDIAC", rescue_duration=5.0)

    def scenario():
        disp.handle_incident(inc_high)
        # Dojście ~5.2 min + ON_SCENE 4.0 min = ~9.2 min -> w t=11.0 zespół jest w trakcie EVACUATING!
        yield env.timeout(11.0)
        assert r1.state == RescuerState.EVACUATING and r2.state == RescuerState.EVACUATING
        disp.handle_incident(inc_crit)
        # Nie wolno wywłaszczyć patrolu z EVACUATING -> W_CRIT musi poczekać w kolejce!
        assert r1.current_incident is inc_high
        assert inc_crit in disp.pending_incidents

    env.process(scenario())
    env.run(until=60.0)
    assert inc_high.is_evacuated is True
    # Po powrocie pary z ewakuacji do bazy i oddaniu noszy para podejmuje W_CRIT z kolejki (test poprawki H3!)
    assert inc_crit.is_resolved is True


def test_incident_release_preempted_rescuer_trims_extra_arrival_slots():
    env = simpy.Environment()
    inc = Incident("W_TRIM", target_node=2, priority=Priority.CRITICAL, required_rescuers=2)
    inc.init_events(env)
    inc.assigned_rescuers.extend(["R1", "R2", "R3", "R4"])
    inc.arrival_events.extend([env.event(), env.event()])
    assert len(inc.arrival_events) == 4

    # R4 zostaje wywłaszczony przed dotarciem -> liczba slotów powinna spaść do 3 (bez zakleszczenia AllOf)
    inc.release_preempted_rescuer("R4")
    assert len(inc.assigned_rescuers) == 3
    assert len(inc.arrival_events) == 3

    # R1 dociera i następnie zostaje wywłaszczony -> liczba slotów nadal >= required_rescuers (2)
    inc.register_arrival(env, "R1")
    inc.release_preempted_rescuer("R1")
    assert len(inc.assigned_rescuers) == 2
    assert len(inc.arrival_events) == 2
    assert all(not ev.triggered for ev in inc.arrival_events)


def test_group_mode_minor_injury_and_critical_cardiac_do_not_falsely_require_stretcher():
    """
    Regresja H1: podniesienie `required_rescuers` z 1 do 2 przez zasadę BHP dwójki (`gopr_pairs`)
    nie może wymuszać pobrania noszy alpejskich ani dla `MINOR_INJURY`, ani dla `CRITICAL_CARDIAC`.
    """
    env = simpy.Environment()
    routing = MockRoutingService(default_edge_time=2.0)
    base_low = RescueBase("B_LOW", "Baza Low", 49.54, 20.11, node_id=0, professionals=2, stretchers=1, aed_units=0)
    base_crit = RescueBase("B_CRIT", "Baza Crit", 49.55, 20.12, node_id=3, professionals=2, stretchers=0, aed_units=1)
    base_low.reset_runtime_resources(env)
    base_crit.reset_runtime_resources(env)

    r1 = Rescuer(env, "L1", routing_service=routing, base=base_low)
    r2 = Rescuer(env, "L2", routing_service=routing, base=base_low)
    c1 = Rescuer(env, "C1", routing_service=routing, base=base_crit)
    c2 = Rescuer(env, "C2", routing_service=routing, base=base_crit)

    disp = Dispatcher(env, [r1, r2, c1, c2], routing_service=routing, patrol_policy=PatrolPolicy.gopr_pairs())

    inc_minor = Incident("W_LOW_BHP", target_node=1, priority=Priority.LOW, required_rescuers=1, incident_type="MINOR_INJURY", rescue_duration=5.0)
    inc_crit = Incident("W_CRIT_BHP", target_node=4, priority=Priority.CRITICAL, required_rescuers=1, incident_type="CRITICAL_CARDIAC", rescue_duration=5.0)

    disp.handle_incident(inc_minor)
    disp.handle_incident(inc_crit)

    assert inc_minor.required_rescuers == 2
    assert inc_crit.required_rescuers == 2
    policy = GOPREquipmentRequirementPolicy()
    assert policy.required_equipment(inc_minor) == set()
    assert policy.required_equipment(inc_crit) == {EquipmentItem.AED}

    env.run(until=1.0)
    assert base_low.available_stretchers == 1
    assert not r1.has_stretcher and not r2.has_stretcher
    assert base_crit.available_aed == 0
    assert set(inc_crit.assigned_rescuers) == {"C1", "C2"}

    env.run(until=40.0)
    assert inc_minor.is_resolved is True
    assert inc_crit.is_resolved is True
    assert base_crit.available_aed == 1


def test_exhausted_rescuer_in_base_does_not_poison_rested_colleagues():
    """
    Regresja zatruwania klastra bazy: obecność 1 wyczerpanego ratownika (< 30% glikogenu) w bazie
    nie może blokować wyjazdu wypoczętej dwójki (`100%`) stojącej w tej samej stacji.
    """
    env = simpy.Environment()
    routing = MockRoutingService(default_edge_time=2.0)
    base = RescueBase("B0", "Baza 0", 49.54, 20.11, node_id=0, professionals=3)
    base.reset_runtime_resources(env)

    tired = Rescuer(env, "TIRED_1", routing_service=routing, base=base, energy_tracker=RescuerEnergyTracker(initial_energy_kj=8370.0 * 0.05))
    fresh1 = Rescuer(env, "FRESH_1", routing_service=routing, base=base)
    fresh2 = Rescuer(env, "FRESH_2", routing_service=routing, base=base)

    disp = Dispatcher(env, [tired, fresh1, fresh2], routing_service=routing, patrol_policy=PatrolPolicy.gopr_pairs())
    inc = Incident("W_NO_POISON", target_node=3, priority=Priority.LOW, incident_type="MINOR_INJURY", rescue_duration=5.0)
    disp.handle_incident(inc)

    assert set(inc.assigned_rescuers) == {"FRESH_1", "FRESH_2"}
    assert tired.state == RescuerState.IDLE
    env.run(until=40.0)
    assert inc.is_resolved is True


def test_location_key_isolates_co_located_bases_and_passing_field_patrols():
    """
    Regresja MEDIUM #2: dwie różne stacje przypięte do tego samego węzła (np. Stare_Wierchy i CSR_Rabka)
    oraz przechodzący przez ten węzeł patrol RETURNING z innej bazy muszą tworzyć rozłączne klastry,
    aby baza z quadem i AED nie traciła swojej ETA ani widoczności w `_find_best_equipped_base_unit`.
    """
    from src.routing import GorceTrailRoutingService

    env = simpy.Environment()
    routing = GorceTrailRoutingService()
    b_stare = RescueBase("Stare_Wierchy", "Stare Wierchy", 49.5600, 20.0240, node_id="Stare_Wierchy", professionals=2, quads=1, aed_units=1)
    b_rabka = RescueBase("CSR_Rabka", "CSR Rabka", 49.6100, 19.9600, node_id="Stare_Wierchy", professionals=2, quads=0, aed_units=0)
    b_turb = RescueBase("Schronisko_Turbacz", "Turbacz", 49.5428, 20.1116, node_id="Schronisko_Turbacz", professionals=2, quads=0, aed_units=0)
    for b in (b_stare, b_rabka, b_turb):
        b.reset_runtime_resources(env)

    s1 = Rescuer(env, "S1", routing_service=routing, base=b_stare)
    s2 = Rescuer(env, "S2", routing_service=routing, base=b_stare)
    c1 = Rescuer(env, "C1", routing_service=routing, base=b_rabka)
    c2 = Rescuer(env, "C2", routing_service=routing, base=b_rabka)
    t1 = Rescuer(env, "T1", routing_service=routing, base=b_turb)
    t2 = Rescuer(env, "T2", routing_service=routing, base=b_turb)
    t1.current_node = "Stare_Wierchy"
    t1.state = RescuerState.RETURNING
    t2.current_node = "Stare_Wierchy"
    t2.state = RescuerState.RETURNING

    disp = Dispatcher(env, [s1, s2, c1, c2, t1, t2], routing_service=routing, patrol_policy=PatrolPolicy.gopr_pairs(disable_quads=False))
    inc_crit = Incident("W_CRIT_ISO", target_node="Obidowiec", priority=Priority.CRITICAL, incident_type="CRITICAL_CARDIAC", rescue_duration=5.0)

    evaluated = disp._evaluate_candidate_clusters([s1, s2, c1, c2, t1, t2], inc_crit)
    assert len(evaluated) == 3  # osobne klastry: Stare_Wierchy, CSR_Rabka oraz przechodzący patrol z Turbacza!

    best_eta, best_unit = disp._find_best_equipped_base_unit([c for c, _ in evaluated], inc_crit, min_size=2)
    assert best_unit is not None and {r.agent_id for r in best_unit} == {"S1", "S2"}
    assert best_eta is not None and best_eta == pytest.approx(disp._estimate_cluster_eta([s1, s2], "Obidowiec"))
    # ETA z quadem w Stare_Wierchy wyraźnie krótsze niż piesze z CSR_Rabka
    assert best_eta < disp._estimate_cluster_eta([c1, c2], "Obidowiec") * 0.60


def test_idle_rescuer_regenerates_beyond_30_percent_and_wakes_up_for_demanding_mission():
    """
    Regresja Etapu 1 (Zadania 1 i 3):
    1. Ratownik wraca do bazy z 10% energii przy oczekującej dalekiej akcji MAJOR_TRAUMA (wymaga > 30%, ale < 85%):
       nie kończy procesu po jednorazowym wybudzeniu na 30%, lecz sprawdza kolejkę co 10 min i sam podejmuje akcję.
    2. Patrol w bazie z 40% energii nie jest wstrzymywany przed wyjściem na CRITICAL_CARDIAC (NZK),
       o ile ma energię na samo dotarcie (`avail_kj > e_outbound_kj`).
    """
    from src.routing import GorceTrailRoutingService

    env = simpy.Environment()
    routing = GorceTrailRoutingService()
    base = RescueBase(
        "Kowaniec_NowyTarg",
        "Kowaniec",
        49.5080,
        20.0610,
        node_id="Kowaniec_NowyTarg",
        professionals=2,
        stretchers=1,
        aed_units=1,
        has_ambulance_access=True,
    )
    base.reset_runtime_resources(env)

    r_low = Rescuer(
        env,
        "R_LOW",
        routing_service=routing,
        base=base,
        energy_tracker=RescuerEnergyTracker(initial_energy_kj=8370.0 * 0.10),
    )
    r_card = Rescuer(
        env,
        "R_CARD",
        routing_service=routing,
        base=base,
        energy_tracker=RescuerEnergyTracker(initial_energy_kj=8370.0 * 0.50),
    )
    disp = Dispatcher(env, [r_low], routing_service=routing, patrol_policy=PatrolPolicy.solo_legacy())

    # Daleka akcja MAJOR_TRAUMA: na starcie przy 10% (i także przy 30.01%) brakuje energii na dojście + pracę + 15% rezerwy.
    inc_far = Incident(
        "W_FAR_TRAUMA",
        target_node="Dolina_Kamienicy_Wiatrolomy",
        priority=Priority.HIGH,
        incident_type="MAJOR_TRAUMA",
        required_rescuers=1,
        rescue_duration=20.0,
    )
    disp.pending_incidents.append(inc_far)
    e_out, e_scene = r_low.energy_estimator.estimate_outbound_and_scene_kj(
        start_node="Kowaniec_NowyTarg",
        target_node="Dolina_Kamienicy_Wiatrolomy",
        routing_service=routing,
        rescue_duration_min=20.0,
        foot_speed_factor=r_low.foot_speed_factor,
        outbound_load_kg=13.6 + 14.0,
    )
    assert (0.30 * 8370.0) - (e_out + e_scene) < 0.15 * 8370.0

    # Symulujemy powrót ratownika z 10% do IDLE -> uruchamia pętlę regeneracji > 30%
    r_low.energy_tracker.mark_active_departure(0.0)
    r_low.current_node = "Kowaniec_NowyTarg"
    r_low.state = RescuerState.IDLE
    r_low.process = env.process(r_low._mission_lifecycle())

    # Po przekroczeniu 30% (~69 min) nadal czeka i regeneruje się dalej (nie umiera!)
    env.run(until=80.0)
    assert inc_far in disp.pending_incidents
    assert r_low.process.is_alive is True

    # Po dalszej regeneracji sam podejmuje W_FAR_TRAUMA i kończy akcję
    env.run(until=900.0)
    assert inc_far.is_resolved is True

    # Asercja NZK: przy 50% energii w bazie (wystarczy na samo dojście, ale brak 15% rezerwy po pracy)
    # CRITICAL_CARDIAC jest od razu dopuszczony do wyjazdu.
    evaluator = DispatchEligibilityEvaluator()
    inc_nzk = Incident(
        "W_NZK_50",
        target_node="Schronisko_Turbacz",
        priority=Priority.CRITICAL,
        incident_type="CRITICAL_CARDIAC",
        required_rescuers=1,
        rescue_duration=60.0,
    )
    e_out_nzk, e_scene_nzk = r_card.energy_estimator.estimate_outbound_and_scene_kj(
        start_node="Kowaniec_NowyTarg",
        target_node="Schronisko_Turbacz",
        routing_service=routing,
        rescue_duration_min=60.0,
        foot_speed_factor=r_card.foot_speed_factor,
        outbound_load_kg=13.6 + 2.5,
    )
    assert 0.50 * 8370.0 > e_out_nzk
    assert (0.50 * 8370.0) - (e_out_nzk + e_scene_nzk) < 0.15 * 8370.0

    verdict_nzk = evaluator.evaluate_candidate_unit(
        unit=[r_card],
        unit_eta_min=60.0,
        incident=inc_nzk,
        fleet=[r_card],
        routing_service=routing,
        now_min=0.0,
    )
    assert verdict_nzk.is_eligible is True
    assert verdict_nzk.decision == CandidateDispatchDecision.DISPATCH_FULL


def test_regenerating_base_reserved_for_high_priority_and_idle_watcher_wakes_up():
    """
    Baza 2-osobowa z 35% glikogenu (uśpiona w IDLE bez żywego procesu SimPy):
    1. Napływa dalekie MAJOR_TRAUMA (HIGH, req=2) -> trafia do pending_incidents i uruchamia watcher regeneracji.
    2. W t=5 napływa bliskie MINOR_INJURY (LOW, req=2) -> nie może podkraść regenerującej się bazy.
    3. Po dogenerowaniu baza obsługuje najpierw HIGH, a po powrocie także LOW.
    """
    from src.routing import GorceTrailRoutingService

    env = simpy.Environment()
    routing = GorceTrailRoutingService()
    base = RescueBase(
        "Kowaniec_NowyTarg",
        "Kowaniec",
        49.5080,
        20.0610,
        node_id="Kowaniec_NowyTarg",
        professionals=2,
        stretchers=1,
        aed_units=1,
        has_ambulance_access=True,
    )
    base.reset_runtime_resources(env)

    r1 = Rescuer(
        env,
        "R1",
        routing_service=routing,
        base=base,
        energy_tracker=RescuerEnergyTracker(initial_energy_kj=8370.0 * 0.35),
    )
    r2 = Rescuer(
        env,
        "R2",
        routing_service=routing,
        base=base,
        energy_tracker=RescuerEnergyTracker(initial_energy_kj=8370.0 * 0.35),
    )
    disp = Dispatcher(env, [r1, r2], routing_service=routing, patrol_policy=PatrolPolicy.gopr_pairs())

    inc_high = Incident(
        "W_HIGH_RESERVE",
        target_node="Dolina_Kamienicy_Wiatrolomy",
        priority=Priority.HIGH,
        incident_type="MAJOR_TRAUMA",
        required_rescuers=2,
        rescue_duration=20.0,
        created_at=0.0,
    )
    inc_low = Incident(
        "W_LOW_WAIT",
        target_node="Schronisko_Turbacz",
        priority=Priority.LOW,
        incident_type="MINOR_INJURY",
        required_rescuers=2,
        rescue_duration=10.0,
        created_at=5.0,
    )

    disp.handle_incident(inc_high)
    assert inc_high in disp.pending_incidents
    assert r1.process is not None and r1.process.is_alive
    assert r2.process is not None and r2.process.is_alive

    env.run(until=5.0)
    disp.handle_incident(inc_low)
    assert inc_low in disp.pending_incidents
    assert r1.current_incident is None and r2.current_incident is None

    env.run(until=1500.0)
    assert inc_high.is_resolved is True
    assert inc_low.is_resolved is True
    assert inc_high.first_arrival_time is not None
    assert inc_low.first_arrival_time is not None
    assert inc_high.first_arrival_time < inc_low.first_arrival_time


def test_sleeping_idle_rescuer_interrupted_immediately_on_dispatch():
    """
    Ratownik śpiący w `_wait_for_base_recovery_if_pending()` zostaje natychmiast przerwany
    w tym samym tiku `env.now` przy dysponowaniu (bez czekania do końca 10-minutowego timeoutu).
    """
    env = simpy.Environment()
    routing = MockRoutingService(default_edge_time=2.0)
    base = RescueBase("B0", "Baza 0", 49.54, 20.11, node_id=0, professionals=1, aed_units=1)
    base.reset_runtime_resources(env)

    r = Rescuer(
        env,
        "R_SLEEP",
        routing_service=routing,
        base=base,
        energy_tracker=RescuerEnergyTracker(initial_energy_kj=8370.0 * 0.50),
    )
    disp = Dispatcher(env, [r], routing_service=routing, patrol_policy=PatrolPolicy.solo_legacy())

    # Dodajemy odległy/wymagający wpis w pending_incidents, aby watcher zasnął na timeout 10 min
    dummy_pending = Incident(
        "W_DUMMY",
        target_node=50,
        priority=Priority.LOW,
        incident_type="MINOR_INJURY",
        required_rescuers=1,
        rescue_duration=10.0,
    )
    disp.pending_incidents.append(dummy_pending)
    r.ensure_idle_recovery_watcher()
    env.run(until=1.0)
    assert r.state == RescuerState.IDLE
    assert r.process is not None and r.process.is_alive

    # Nowy incydent w zasięgu w t=1.0 musi natychmiast obudzić ratownika (dotarcie w t=3.0, nie t=12.0!)
    inc_now = Incident(
        "W_NOW",
        target_node=1,
        priority=Priority.LOW,
        incident_type="MINOR_INJURY",
        required_rescuers=1,
        rescue_duration=2.0,
        created_at=1.0,
    )
    disp.handle_incident(inc_now)
    assert r.current_incident is inc_now

    env.run(until=4.0)
    assert inc_now.first_arrival_time == pytest.approx(3.0, abs=0.01)
