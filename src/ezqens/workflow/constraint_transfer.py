"""Slot-based constraint transfer for Manual Fit to all Q only."""

from __future__ import annotations

from collections.abc import Collection
from dataclasses import dataclass, field
from enum import StrEnum

from ezqens.fitting import (
    BACKGROUND_COMPONENT,
    ELASTIC_COMPONENT,
    ComponentFamily,
    ComponentIdentity,
    ManualParameterIntent,
    ParameterFamily,
    ParameterReference,
)

from .manual_state import (
    ManualCenterGroupState,
    ManualLorentzianState,
    ManualModelState,
    ManualParameterTieState,
)

_TIEABLE = (ParameterFamily.AREA, ParameterFamily.CENTER, ParameterFamily.FWHM)


class TieKind(StrEnum):
    """Manual topology that can own a transferable tie relationship."""

    LEGACY_SHARED_CENTER = "legacy_shared_center"
    CENTER_GROUP = "center_group"
    PARAMETER_TIE = "parameter_tie"


@dataclass(frozen=True, slots=True)
class TieIdentity:
    """Key of one relationship in the anchor model, not a cross-Q identity."""

    kind: TieKind
    group_id: str | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.kind, TieKind):
            raise ValueError("tie kind must be a TieKind")
        if self.kind is TieKind.LEGACY_SHARED_CENTER:
            if self.group_id is not None:
                raise ValueError("legacy shared center must not have a group_id")
        elif (
            not isinstance(self.group_id, str)
            or not self.group_id
            or self.group_id != self.group_id.strip()
        ):
            raise ValueError("tie group_id must be a canonical nonempty string")


@dataclass(frozen=True, slots=True)
class BoundsTransferItem:
    """User limits, or two None values for No limit."""

    reference: ParameterReference
    lower: float | None
    upper: float | None


@dataclass(frozen=True, slots=True)
class FixedTransferItem:
    """The fixed value, or None for Free."""

    reference: ParameterReference
    value: float | None


@dataclass(frozen=True, slots=True)
class ActiveTieConstraint:
    """One complete relationship. All members toggle together."""

    identity: TieIdentity
    members: tuple[ParameterReference, ...]


@dataclass(frozen=True, slots=True)
class ActiveTransferableConstraints:
    """The anchor's complete S5 item list, including cleared states."""

    bounds: tuple[BoundsTransferItem, ...]
    fixed: tuple[FixedTransferItem, ...]
    ties: tuple[ActiveTieConstraint, ...]
    not_tied: tuple[ParameterReference, ...]

    @property
    def center_ties(self) -> tuple[ActiveTieConstraint, ...]:
        """Active center relationships displayed by the v1.0 dialog."""

        return tuple(
            item
            for item in self.ties
            if item.members[0].family is ParameterFamily.CENTER
        )


type _Bounds = tuple[float | None, float | None]
_NO_LIMIT: _Bounds = (None, None)


def _bounds(intent: ManualParameterIntent) -> _Bounds:
    if intent.user_bounds_enabled:
        return intent.user_lower_limit, intent.user_upper_limit
    return _NO_LIMIT


@dataclass(frozen=True, slots=True)
class _BoundsFields:
    enabled: bool = False
    limits: _Bounds = _NO_LIMIT

    @classmethod
    def own(cls, intent: ManualParameterIntent | None) -> _BoundsFields:
        if intent is None:
            return cls()
        return cls(
            intent.user_bounds_enabled,
            (intent.user_lower_limit, intent.user_upper_limit),
        )

    @property
    def effective(self) -> _Bounds:
        return self.limits if self.enabled else _NO_LIMIT

    def overwrite(self, effective: _Bounds) -> _BoundsFields:
        if effective == _NO_LIMIT:
            return _BoundsFields(False, self.limits)
        return _BoundsFields(True, effective)


def _fixed(intent: ManualParameterIntent) -> float | None:
    return None if intent.free else intent.current_value


def _relationships(model: ManualModelState) -> tuple[ActiveTieConstraint, ...]:
    """Stored relationships, including those equivalent to an independent slot."""
    elastic = ParameterReference(ELASTIC_COMPONENT, ParameterFamily.CENTER)
    if model.elastic_area is not None and model.elastic_center_group is None:
        legacy = [elastic]
    else:
        legacy = []
    legacy.extend(
        ParameterReference(item.identity, ParameterFamily.CENTER)
        for item in model.lorentzians
        if item.center is None and item.center_group is None
    )
    members = tuple(ref for ref in legacy if model.tie_for(ref) is None)
    ties = []
    if members:
        ties.append(
            ActiveTieConstraint(TieIdentity(TieKind.LEGACY_SHARED_CENTER), members)
        )
    ties.extend(
        ActiveTieConstraint(
            TieIdentity(TieKind.CENTER_GROUP, item.group_id),
            model.center_group_members(item.group_id),
        )
        for item in model.center_groups
    )
    ties.extend(
        ActiveTieConstraint(
            TieIdentity(TieKind.PARAMETER_TIE, item.group_id), item.members
        )
        for item in model.parameter_ties
    )
    return tuple(ties)


def active_transferable_constraints(
    model: ManualModelState,
) -> ActiveTransferableConstraints:
    """Describe every selectable anchor item, including No limit, Free and Not tied."""

    intents = {ref: model.parameter_intent(ref) for ref in model.parameter_references()}
    ties = tuple(item for item in _relationships(model) if len(item.members) > 1)
    tied = {ref for item in ties for ref in item.members}
    return ActiveTransferableConstraints(
        tuple(
            BoundsTransferItem(ref, *_bounds(intent)) for ref, intent in intents.items()
        ),
        tuple(
            FixedTransferItem(ref, _fixed(intent)) for ref, intent in intents.items()
        ),
        ties,
        tuple(ref for ref in intents if ref.family in _TIEABLE and ref not in tied),
    )


class TransferCategory(StrEnum):
    BOUNDS = "bounds"
    FIXED = "fixed"
    TIE = "tie"


@dataclass(frozen=True, slots=True)
class TransferItemKey:
    category: TransferCategory
    item: ParameterReference | TieIdentity


@dataclass(frozen=True, slots=True)
class MultiQConstraintTransferPolicy:
    """Checked S5 items from one anchor; unchecked items retain own state."""

    model: ManualModelState = field(repr=False)
    bounds: frozenset[ParameterReference] = field(default_factory=frozenset)
    fixed: frozenset[ParameterReference] = field(default_factory=frozenset)
    ties: frozenset[ParameterReference | TieIdentity] = field(default_factory=frozenset)
    keep_existing: frozenset[TransferItemKey] = field(default_factory=frozenset)

    def __post_init__(self) -> None:
        if not isinstance(self.model, ManualModelState):
            raise ValueError("model must be a ManualModelState")
        for name in ("bounds", "fixed", "ties", "keep_existing"):
            object.__setattr__(self, name, frozenset(getattr(self, name)))
        if not self.checked_items <= _item_keys(self.model):
            raise ValueError(
                "constraint transfer selection contains an unknown anchor item"
            )
        if not self.keep_existing <= self.checked_items:
            raise ValueError("keep-existing items must be checked for transfer")

    @property
    def checked_items(self) -> frozenset[TransferItemKey]:
        return frozenset(
            [TransferItemKey(TransferCategory.BOUNDS, ref) for ref in self.bounds]
            + [TransferItemKey(TransferCategory.FIXED, ref) for ref in self.fixed]
            + [TransferItemKey(TransferCategory.TIE, item) for item in self.ties]
        )


def _item_keys(model: ManualModelState) -> frozenset[TransferItemKey]:
    return frozenset(_anchor_items(_SlotState(model)))


def _checked_policy(
    source: ManualModelState, policy: MultiQConstraintTransferPolicy | None
) -> MultiQConstraintTransferPolicy:
    if policy is None:
        return MultiQConstraintTransferPolicy(source)
    if not isinstance(policy, MultiQConstraintTransferPolicy):
        raise ValueError("transfer_policy must be a MultiQConstraintTransferPolicy")
    if policy.model != source:
        raise ValueError(
            "constraint transfer policy does not belong to the anchor model"
        )
    return policy


@dataclass(frozen=True, slots=True)
class ParameterSlot:
    """A visible component position and its typed parameter family."""

    component_family: ComponentFamily
    number: int  # One-based Lorentzian position; 0 for Elastic and Background.
    parameter_family: ParameterFamily


type _Membership = frozenset[ParameterSlot]
type TransferItemState = _Bounds | float | None | tuple[_Membership, ...]


@dataclass(frozen=True, slots=True)
class TransferConflictTarget:
    """A target group and the own setting an overwrite would replace."""

    group_index: int
    own_state: TransferItemState


@dataclass(frozen=True, slots=True)
class TransferConflict:
    """One overwrite choice and its affected targets, in group-index order.

    States use a limit pair for Bounds, a value or None for Fixed, and a
    tuple of membership sets for Tie. The empty tuple means Not tied.
    """

    key: TransferItemKey
    anchor_state: TransferItemState
    targets: tuple[TransferConflictTarget, ...]


class _SlotState:
    def __init__(self, model: ManualModelState | None) -> None:
        self.slots: dict[ParameterReference, ParameterSlot] = {}
        self.refs: dict[ParameterSlot, ParameterReference] = {}
        self.intents: dict[ParameterSlot, ManualParameterIntent] = {}
        self.ties: dict[TieIdentity, _Membership] = {}
        self.tie_for: dict[ParameterSlot, _Membership] = {}
        if model is not None:
            numbers = dict(model.lorentzian_numbers)
            for ref in model.parameter_references():
                slot = ParameterSlot(
                    ref.component.family, numbers.get(ref.component, 0), ref.family
                )
                self.slots[ref] = slot
                self.refs[slot] = ref
                self.intents[slot] = model.parameter_intent(ref)
            for tie in _relationships(model):
                membership = frozenset(self.slots[ref] for ref in tie.members)
                self.ties[tie.identity] = membership
                if len(membership) > 1:
                    self.tie_for.update((slot, membership) for slot in membership)

    def state(
        self, category: TransferCategory, slots: _Membership
    ) -> TransferItemState:
        if category is TransferCategory.TIE:
            # One selected anchor relationship can touch several disjoint own ties.
            return tuple(
                membership
                for membership in self.ties.values()
                if len(membership) > 1 and membership & slots
            )
        intent = self.intents.get(next(iter(slots)))
        if category is TransferCategory.BOUNDS:
            return _NO_LIMIT if intent is None else _bounds(intent)
        return None if intent is None else _fixed(intent)


def _anchor_items(source: _SlotState) -> dict[TransferItemKey, _Membership]:
    items = {}
    for ref, slot in source.slots.items():
        member = frozenset((slot,))
        items[TransferItemKey(TransferCategory.BOUNDS, ref)] = member
        items[TransferItemKey(TransferCategory.FIXED, ref)] = member
        if ref.family in _TIEABLE and slot not in source.tie_for:
            items[TransferItemKey(TransferCategory.TIE, ref)] = member
    items.update(
        (TransferItemKey(TransferCategory.TIE, identity), membership)
        for identity, membership in source.ties.items()
        if len(membership) > 1
    )
    return items


def _noncleared(category: TransferCategory, state: TransferItemState) -> bool:
    if category is TransferCategory.BOUNDS:
        return state != _NO_LIMIT
    if category is TransferCategory.TIE:
        return state != ()
    return state is not None  # Fixed zero is a setting.


def _conflicts(
    source: ManualModelState,
    targets: Collection[tuple[int, ManualModelState | None]],
    policy: MultiQConstraintTransferPolicy,
) -> tuple[TransferConflict, ...]:
    anchor = _SlotState(source)
    own_states = [(index, _SlotState(model)) for index, model in targets]
    overwrites = policy.checked_items - policy.keep_existing
    conflicts = []
    for key, slots in _anchor_items(anchor).items():
        if key not in overwrites:
            continue
        anchor_state = anchor.state(key.category, slots)
        differing = []
        for index, own in own_states:
            value = own.state(key.category, slots)
            if _noncleared(key.category, value) and value != anchor_state:
                differing.append(TransferConflictTarget(index, value))
        if differing:
            conflicts.append(TransferConflict(key, anchor_state, tuple(differing)))
    return tuple(conflicts)


def _target_model(
    source: ManualModelState,
    target: ManualModelState | None,
    policy: MultiQConstraintTransferPolicy,
) -> ManualModelState:
    anchor = _SlotState(source)
    own = _SlotState(target)
    use_anchor: set[TransferItemKey] = set()
    checked = policy.checked_items
    for key, slots in _anchor_items(anchor).items():
        if key in checked:
            own_state = own.state(key.category, slots)
            if (
                key not in policy.keep_existing
                or not _noncleared(key.category, own_state)
                or own_state == anchor.state(key.category, slots)
            ):
                use_anchor.add(key)

    own_bounds = {
        slot: _BoundsFields.own(own.intents.get(slot)) for slot in anchor.refs
    }
    bounds = own_bounds.copy()
    anchor_bounds_slots = {
        slot
        for slot, ref in anchor.refs.items()
        if TransferItemKey(TransferCategory.BOUNDS, ref) in use_anchor
    }
    fixed: dict[ParameterSlot, float | None] = {}
    for slot, intent in anchor.intents.items():
        ref = anchor.refs[slot]
        previous = own.intents.get(slot)
        if slot in anchor_bounds_slots:
            bounds[slot] = own_bounds[slot].overwrite(_bounds(intent))
        fixed[slot] = (
            _fixed(intent)
            if TransferItemKey(TransferCategory.FIXED, ref) in use_anchor
            else None
            if previous is None
            else _fixed(previous)
        )

    # Anchor relationships and explicit Not tied items take precedence over own ties.
    transfers = {
        identity: slots
        for identity, slots in anchor.ties.items()
        if TransferItemKey(TransferCategory.TIE, identity) in use_anchor
    }
    overridden = {slot for slots in transfers.values() for slot in slots}
    overridden.update(
        anchor.slots[key.item]
        for key in use_anchor
        if key.category is TransferCategory.TIE
        and isinstance(key.item, ParameterReference)
    )
    relationships = list(transfers.items())
    # Most starts are placeholders until predecessor seeding. A free shared
    # slot also needs a real local start if the predecessor's members disagree.
    starts = {
        slot: 0.0
        if slot.parameter_family is ParameterFamily.CENTER
        else intent.current_value
        for slot, intent in anchor.intents.items()
    }

    def share_bounds(slots: _Membership, effective: _Bounds | None) -> None:
        # A relationship has room for only one pair of stored numbers. Retain
        # the first own pair with any numbers in visible order, without mixing
        # numbers from different members or importing anchor dormant numbers.
        ordered = tuple(slot for slot in anchor.refs if slot in slots)
        retained = next(
            (
                own_bounds[slot]
                for slot in ordered
                if own_bounds[slot].limits != _NO_LIMIT
            ),
            own_bounds[ordered[0]],
        )
        shared = retained if effective is None else retained.overwrite(effective)
        bounds.update(dict.fromkeys(slots, shared))

    for slots in transfers.values():
        first = next(iter(slots))  # Anchor intent is already shared.
        effective = {bounds[slot].effective for slot in slots}
        if len(effective) > 1:
            share_bounds(slots, _bounds(anchor.intents[first]))
        elif effective != {_NO_LIMIT} or slots & anchor_bounds_slots:
            share_bounds(slots, effective.pop())
        else:
            share_bounds(slots, None)
        if len({fixed[slot] for slot in slots}) > 1:
            fixed.update(dict.fromkeys(slots, _fixed(anchor.intents[first])))
        starts.update(dict.fromkeys(slots, anchor.intents[first].current_value))
    for identity, slots in own.ties.items():
        if not slots <= anchor.refs.keys() or slots & overridden:
            continue
        anchor_bounds = {bounds[slot].effective for slot in slots & anchor_bounds_slots}
        anchor_fixed = {
            fixed[slot]
            for slot in slots
            if TransferItemKey(TransferCategory.FIXED, anchor.refs[slot]) in use_anchor
        }
        if len(anchor_bounds) > 1 or len(anchor_fixed) > 1:
            continue
        if anchor_bounds:
            share_bounds(slots, anchor_bounds.pop())
        if anchor_fixed:
            fixed.update(dict.fromkeys(slots, anchor_fixed.pop()))
        relationships.append((identity, slots))
        starts.update(
            dict.fromkeys(slots, own.intents[next(iter(slots))].current_value)
        )
    intents = {
        slot: ManualParameterIntent(
            starts[slot] if fixed_value is None else fixed_value,
            free=fixed_value is None,
            user_lower_limit=fields.limits[0],
            user_upper_limit=fields.limits[1],
            user_bounds_enabled=fields.enabled,
        )
        for slot, fields in bounds.items()
        for fixed_value in (fixed[slot],)
    }
    try:
        return _build_model(source, anchor, intents, relationships)
    except ValueError as error:
        raise RuntimeError("inconsistent S5 slot resolution") from error


def _build_model(
    source: ManualModelState,
    anchor: _SlotState,
    intents: dict[ParameterSlot, ManualParameterIntent],
    relationships: list[tuple[TieIdentity, _Membership]],
) -> ManualModelState:
    by_ref = {anchor.refs[slot]: intent for slot, intent in intents.items()}

    def get(
        component: ComponentIdentity, family: ParameterFamily
    ) -> ManualParameterIntent:
        return by_ref[ParameterReference(component, family)]

    elastic = ParameterReference(ELASTIC_COMPONENT, ParameterFamily.CENTER)
    center_groups: list[ManualCenterGroupState] = []
    center_ids: dict[ParameterReference, str] = {}
    ties: list[ManualParameterTieState] = []
    legacy_members: tuple[ParameterReference, ...] = ()
    shift = by_ref.get(elastic)
    elastic_slot = anchor.slots.get(elastic)
    grouped_elastic = any(
        identity.kind is TieKind.CENTER_GROUP and elastic_slot in slots
        for identity, slots in relationships
    )
    # Reserve existing names, including ones encountered later.
    names = {identity for identity, _ in relationships}
    used: set[TieIdentity] = set()
    for identity, slots in relationships:
        members = tuple(ref for ref, slot in anchor.slots.items() if slot in slots)
        intent = by_ref[members[0]]
        kind, group = identity.kind, identity.group_id
        if kind is TieKind.LEGACY_SHARED_CENTER:
            if elastic in members or (
                (elastic not in by_ref or grouped_elastic) and not legacy_members
            ):
                legacy_members, shift = members, intent
                continue
            # A separate L-only legacy relationship cannot share the elastic shift.
            # Represent its exact membership using an ordinary named center group.
            kind, group = TieKind.CENTER_GROUP, "legacy-centers"
        assert group is not None
        group_key = TieIdentity(kind, group)
        if group_key in used or (group_key != identity and group_key in names):
            suffix = 2
            while TieIdentity(kind, f"{group}-{suffix}") in names | used:
                suffix += 1
            group = f"{group}-{suffix}"
        used.add(TieIdentity(kind, group))
        if kind is TieKind.CENTER_GROUP:
            center_groups.append(ManualCenterGroupState(group, intent))
            center_ids.update(dict.fromkeys(members, group))
        else:
            ties.append(ManualParameterTieState(group, members, intent))

    lorentzians = []
    for component in source.lorentzians:
        ref = ParameterReference(component.identity, ParameterFamily.CENTER)
        center_group = center_ids.get(ref)
        lorentzians.append(
            ManualLorentzianState(
                area=get(component.identity, ParameterFamily.AREA),
                fwhm=get(component.identity, ParameterFamily.FWHM),
                center=None
                if center_group is not None or ref in legacy_members
                else by_ref[ref],
                center_group=center_group,
                identity=component.identity,
            )
        )
    return ManualModelState(
        energy_shift=None if elastic in center_ids and not legacy_members else shift,
        elastic_area=by_ref.get(
            ParameterReference(ELASTIC_COMPONENT, ParameterFamily.AREA)
        ),
        lorentzians=tuple(lorentzians),
        background=source.background,
        b0=by_ref.get(ParameterReference(BACKGROUND_COMPONENT, ParameterFamily.OFFSET)),
        b1=by_ref.get(ParameterReference(BACKGROUND_COMPONENT, ParameterFamily.SLOPE)),
        center_groups=tuple(center_groups),
        elastic_center_group=center_ids.get(elastic),
        parameter_ties=tuple(ties),
    )
