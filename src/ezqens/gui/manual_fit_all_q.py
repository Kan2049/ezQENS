"""Manual Fit-to-all-Q controls over the validated S5 workflow seam."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from threading import Event
from typing import cast

from PySide6.QtCore import (
    QObject,
    QSettings,
    QSignalBlocker,
    Qt,
    Signal,
    Slot,
)
from PySide6.QtWidgets import (
    QButtonGroup,
    QCheckBox,
    QDialog,
    QDialogButtonBox,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QRadioButton,
    QScrollArea,
    QVBoxLayout,
    QWidget,
)

from ezqens.fitting import (
    BACKGROUND_COMPONENT,
    ELASTIC_COMPONENT,
    ComponentFamily,
    ComponentIdentity,
    FitResult,
    ParameterFamily,
    ParameterMetadata,
    ParameterReference,
)
from ezqens.gui.display_format import format_number, format_unit
from ezqens.gui.manual_fit import (
    TieSlots,
    allocate_tie_slots,
    manual_tie_color,
    manual_tie_label,
)
from ezqens.gui.unexpected_error import WorkerFailure
from ezqens.workflow import (
    ActiveTransferableConstraints,
    ManualFitDraft,
    ManualModelState,
    MultiQConstraintTransferPolicy,
    ParameterSlot,
    TieIdentity,
    TransferCategory,
    TransferConflict,
    TransferItemKey,
    TransferItemState,
    WorkflowProject,
    active_transferable_constraints,
    fit_all_q_from_current_with_adoption,
)

_TIE_REPLACEMENT_NOTE = (
    "A checked Chain replaces any chain on that parameter at every other Q."
)


def _with_unit(value: str, unit: str) -> str:
    return f"{value} {format_unit(unit)}" if unit else value


def _bounds_text(lower: float | None, upper: float | None, unit: str) -> str:
    if lower is None and upper is None:
        return "No limit"
    lower_text = "−∞" if lower is None else format_number(lower)
    upper_text = "∞" if upper is None else format_number(upper)
    return _with_unit(f"{lower_text} – {upper_text}", unit)


def _fixed_text(value: float | None, unit: str) -> str:
    return "Free" if value is None else _with_unit(format_number(value), unit)


def _component_slot(model: ManualModelState, identity: ComponentIdentity) -> str:
    if identity == ELASTIC_COMPONENT:
        return "Elastic"
    if identity == BACKGROUND_COMPONENT:
        return "Background"
    return f"L{model.lorentzian_number(identity)}"


def semantic_parameter_slot(
    model: ManualModelState,
    reference: ParameterReference,
) -> str:
    """Return a stable GUI preference slot without retaining core identities."""

    return f"{_component_slot(model, reference.component)}.{reference.family.value}"


def semantic_tie_slot(
    model: ManualModelState,
    members: tuple[ParameterReference, ...],
) -> str:
    """Describe a relationship only by its visible semantic member slots."""

    return "+".join(sorted(semantic_parameter_slot(model, item) for item in members))


class TransferDefaultsStore:
    """Small application-owned persistent selection-preference seam."""

    def __init__(self, settings: QSettings | None = None) -> None:
        self._settings = settings or QSettings("ezQENS", "ezQENS")

    def selected(self, category: str, slot: str) -> bool:
        value = self._settings.value(f"manual_fit/transfer/{category}/{slot}")
        if value is None:
            return True
        if isinstance(value, bool):
            return value
        return str(value).casefold() in {"1", "true", "yes"}

    def save(self, selections: Mapping[tuple[str, str], bool]) -> None:
        for (category, slot), selected in selections.items():
            self._settings.setValue(
                f"manual_fit/transfer/{category}/{slot}",
                selected,
            )
        self._settings.sync()


@dataclass(frozen=True)
class TransferRowWidgets:
    """Focused-test access to one rendered parameter row."""

    parameter: QLabel
    bounds: QCheckBox
    fixed: QCheckBox
    tie: QCheckBox | None


class FitAllQTransferDialog(QDialog):
    """Select anchor settings and review workflow-reported overwrites."""

    def __init__(
        self,
        model: ManualModelState,
        parent: QWidget | None = None,
        *,
        metadata: tuple[ParameterMetadata, ...],
        defaults: TransferDefaultsStore | None = None,
        preview_conflicts: Callable[
            [MultiQConstraintTransferPolicy], tuple[TransferConflict, ...] | None
        ]
        | None = None,
        q_values: tuple[float, ...] = (),
        tie_slots: TieSlots | None = None,
    ) -> None:
        super().__init__(parent)
        self.setObjectName("fitToAllQDialog")
        self.setWindowTitle("Fit to All Q")
        self.setModal(True)
        self.model = model
        self.metadata = {item.reference: item for item in metadata}
        self.active: ActiveTransferableConstraints = active_transferable_constraints(
            model
        )
        self.defaults = defaults or TransferDefaultsStore()
        self._preview_conflicts = preview_conflicts
        self._q_values = q_values
        self._tie_slots = tie_slots if tie_slots is not None else {}
        allocate_tie_slots(
            self._tie_slots,
            (
                *(tie.group_id for tie in model.parameter_ties),
                *(group.group_id for group in model.center_groups),
                *(tie.identity.group_id for tie in self.active.ties),
            ),
        )
        self._keep_existing: frozenset[TransferItemKey] = frozenset()
        self.rows: dict[ParameterReference, TransferRowWidgets] = {}
        self.tie_checkboxes: dict[TieIdentity, tuple[QCheckBox, ...]] = {}
        self._not_tied_checkboxes: dict[ParameterReference, QCheckBox] = {}
        self._tie_members = {
            constraint.identity: constraint.members for constraint in self.active.ties
        }
        self._build_ui()

    def _build_ui(self) -> None:
        layout = QVBoxLayout(self)
        layout.setContentsMargins(14, 14, 14, 14)
        layout.setSpacing(8)
        heading = QLabel("Settings to Copy")
        heading.setObjectName("fitAllQTransferTitle")
        explanation = QLabel(
            "Fits every Q starting from this Q's model. Checked settings are copied "
            "to every Q; unchecked settings keep each Q's own value."
        )
        explanation.setWordWrap(True)
        explanation.setProperty("secondary", True)
        layout.addWidget(heading)
        layout.addWidget(explanation)
        tie_explanation = QLabel(_TIE_REPLACEMENT_NOTE)
        tie_explanation.setWordWrap(True)
        tie_explanation.setProperty("secondary", True)
        layout.addWidget(tie_explanation)

        grid_widget = QWidget(self)
        grid = QGridLayout(grid_widget)
        grid.setContentsMargins(0, 4, 0, 4)
        grid.setHorizontalSpacing(10)
        grid.setVerticalSpacing(4)
        for column, text in enumerate(
            ("Parameter", "Bounds", "Unit", "Fixed", "Chain")
        ):
            label = QLabel(text)
            label.setProperty("secondary", True)
            grid.addWidget(label, 0, column)

        bounds = {item.reference: item for item in self.active.bounds}
        fixed = {item.reference: item.value for item in self.active.fixed}
        tie_for_member = {
            member: tie for tie in self.active.ties for member in tie.members
        }
        pending_tie_checks: dict[TieIdentity, list[QCheckBox]] = {}
        for row_index, reference in enumerate(
            self.model.parameter_references(), start=1
        ):
            parameter_metadata = self.metadata[reference]
            parameter = QLabel(self._parameter_label(reference))
            grid.addWidget(parameter, row_index, 0)

            unit = parameter_metadata.unit
            slot = semantic_parameter_slot(self.model, reference)
            bounds_constraint = bounds[reference]
            lower, upper = bounds_constraint.lower, bounds_constraint.upper
            bounds_checkbox = QCheckBox(_bounds_text(lower, upper, ""))
            bounds_checkbox.setChecked(
                (lower is not None or upper is not None)
                and self.defaults.selected("bounds", slot)
            )
            bounds_checkbox.setToolTip(format_unit(unit))
            bounds_checkbox.setAccessibleName(
                f"{parameter.text()} Bounds: {bounds_checkbox.text()}"
            )
            grid.addWidget(bounds_checkbox, row_index, 1, Qt.AlignmentFlag.AlignLeft)

            grid.addWidget(QLabel(format_unit(unit)), row_index, 2)

            fixed_state = fixed[reference]
            fixed_checkbox = QCheckBox(_fixed_text(fixed_state, ""))
            fixed_checkbox.setChecked(
                fixed_state is not None and self.defaults.selected("fixed", slot)
            )
            fixed_checkbox.setToolTip(format_unit(unit))
            fixed_checkbox.setAccessibleName(
                f"{parameter.text()} Fixed: {fixed_checkbox.text()}"
            )
            grid.addWidget(fixed_checkbox, row_index, 3, Qt.AlignmentFlag.AlignLeft)

            tie_constraint = tie_for_member.get(reference)
            tie_checkbox: QCheckBox | None = None
            if tie_constraint is not None:
                group_id = tie_constraint.identity.group_id
                tie_checkbox = QCheckBox(
                    manual_tie_label(self.model, group_id, self._tie_slots)
                )
                slot = semantic_tie_slot(self.model, tie_constraint.members)
                tie_checkbox.setChecked(self.defaults.selected("tie", slot))
                tie_checkbox.setProperty(
                    "tieColor",
                    manual_tie_color(self.model, group_id, self._tie_slots),
                )
                pending_tie_checks.setdefault(tie_constraint.identity, []).append(
                    tie_checkbox
                )
            elif reference in self.active.not_tied:
                tie_checkbox = QCheckBox("None")
                self._not_tied_checkboxes[reference] = tie_checkbox
            if tie_checkbox is None:
                dash = QLabel("None")
                dash.setProperty("secondary", True)
                grid.addWidget(dash, row_index, 4)
            else:
                tie_checkbox.setToolTip(_TIE_REPLACEMENT_NOTE)
                tie_checkbox.setAccessibleName(
                    f"{parameter.text()} Chain: {tie_checkbox.text()}"
                )
                grid.addWidget(tie_checkbox, row_index, 4, Qt.AlignmentFlag.AlignLeft)
            self.rows[reference] = TransferRowWidgets(
                parameter,
                bounds_checkbox,
                fixed_checkbox,
                tie_checkbox,
            )
        self.tie_checkboxes = {
            identity: tuple(checks) for identity, checks in pending_tie_checks.items()
        }
        for identity, checks in self.tie_checkboxes.items():
            for checkbox in checks:
                checkbox.toggled.connect(
                    lambda checked, value=identity: self._set_tie_checked(
                        value, checked
                    )
                )
        layout.addWidget(grid_widget)

        bulk = QHBoxLayout()
        self.transfer_all_button = QPushButton("Copy All")
        self.transfer_none_button = QPushButton("Copy None")
        self.save_defaults_button = QPushButton("Save as Default")
        self.transfer_all_button.clicked.connect(lambda: self._set_all(True))
        self.transfer_none_button.clicked.connect(lambda: self._set_all(False))
        self.save_defaults_button.clicked.connect(self.save_defaults)
        bulk.addWidget(self.transfer_all_button)
        bulk.addWidget(self.transfer_none_button)
        bulk.addStretch(1)
        bulk.addWidget(self.save_defaults_button)
        layout.addLayout(bulk)

        buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Cancel,
            parent=self,
        )
        self.execute_button = buttons.addButton(
            "Fit to All Q",
            QDialogButtonBox.ButtonRole.AcceptRole,
        )
        self.execute_button.setDefault(True)
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)

    def _parameter_label(self, reference: ParameterReference) -> str:
        return (
            f"{_component_slot(self.model, reference.component)} "
            f"{self.metadata[reference].display_label}"
        )

    def _set_tie_checked(self, identity: TieIdentity, checked: bool) -> None:
        for checkbox in self.tie_checkboxes[identity]:
            blocker = QSignalBlocker(checkbox)
            checkbox.setChecked(checked)
            del blocker

    def _set_all(self, checked: bool) -> None:
        for row in self.rows.values():
            row.bounds.setChecked(checked)
            row.fixed.setChecked(checked)
        for checkbox in self._not_tied_checkboxes.values():
            checkbox.setChecked(checked)
        for identity in self.tie_checkboxes:
            self._set_tie_checked(identity, checked)

    def _preference_selections(self) -> dict[tuple[str, str], bool]:
        selections: dict[tuple[str, str], bool] = {}
        for item in self.active.bounds:
            if item.lower is not None or item.upper is not None:
                slot = semantic_parameter_slot(self.model, item.reference)
                selections[("bounds", slot)] = self.rows[
                    item.reference
                ].bounds.isChecked()
        for fixed in self.active.fixed:
            if fixed.value is not None:
                slot = semantic_parameter_slot(self.model, fixed.reference)
                selections[("fixed", slot)] = self.rows[
                    fixed.reference
                ].fixed.isChecked()
        for identity, checks in self.tie_checkboxes.items():
            selections[
                ("tie", semantic_tie_slot(self.model, self._tie_members[identity]))
            ] = checks[0].isChecked()
        return selections

    def save_defaults(self) -> None:
        self.defaults.save(self._preference_selections())

    def transfer_policy(self) -> MultiQConstraintTransferPolicy:
        bounds = frozenset(
            reference for reference, row in self.rows.items() if row.bounds.isChecked()
        )
        fixed = frozenset(
            reference for reference, row in self.rows.items() if row.fixed.isChecked()
        )
        ties: frozenset[ParameterReference | TieIdentity] = frozenset(
            identity
            for identity, checks in self.tie_checkboxes.items()
            if checks[0].isChecked()
        ) | frozenset(
            reference
            for reference, check in self._not_tied_checkboxes.items()
            if check.isChecked()
        )
        return MultiQConstraintTransferPolicy(
            self.model,
            bounds=bounds,
            fixed=fixed,
            ties=ties,
            keep_existing=self._keep_existing,
        )

    def accept(self) -> None:
        if self._preview_conflicts is not None:
            conflicts = self._preview_conflicts(self.transfer_policy())
            if conflicts is None:
                return  # The application reported a workflow error.
            if conflicts:
                popup = _TransferConflictDialog(
                    conflicts,
                    self._q_values,
                    self._conflict_label,
                    self._conflict_state_text,
                    self,
                )
                try:
                    if popup.exec() != QDialog.DialogCode.Accepted:
                        return
                    self._keep_existing = popup.keep_existing
                finally:
                    popup.deleteLater()
        super().accept()

    def _conflict_label(self, key: TransferItemKey) -> str:
        if isinstance(key.item, ParameterReference):
            name = self._parameter_label(key.item)
        else:
            name = " / ".join(
                self._parameter_label(ref) for ref in self._tie_members[key.item]
            )
        return f"{name} · {key.category.value.title()}"

    def _conflict_state_text(
        self, key: TransferItemKey, state: TransferItemState
    ) -> str:
        if key.category is TransferCategory.TIE:
            memberships = cast(tuple[frozenset[ParameterSlot], ...], state)
            if not memberships:
                return "None"
            labels = {
                metadata.reference.family: metadata.display_label
                for metadata in self.metadata.values()
            }
            return "; ".join(
                " + ".join(
                    self._slot_label(slot, labels)
                    for slot in sorted(
                        members,
                        key=lambda item: (
                            item.component_family,
                            item.number,
                            item.parameter_family,
                        ),
                    )
                )
                for members in memberships
            )
        if not isinstance(key.item, ParameterReference):
            raise TypeError("Bounds and Fixed require a parameter reference")
        unit = self.metadata[key.item].unit
        if key.category is TransferCategory.BOUNDS:
            lower, upper = cast(tuple[float | None, float | None], state)
            return _bounds_text(lower, upper, unit)
        return _fixed_text(cast(float | None, state), unit)

    @staticmethod
    def _slot_label(slot: ParameterSlot, labels: Mapping[ParameterFamily, str]) -> str:
        component = (
            f"L{slot.number}"
            if slot.component_family is ComponentFamily.LORENTZIAN
            else slot.component_family.value.title()
        )
        return f"{component} {labels[slot.parameter_family]}"


class _TransferConflictDialog(QDialog):
    """Show overwrite decisions exactly as reported by the workflow preview."""

    def __init__(
        self,
        conflicts: tuple[TransferConflict, ...],
        q_values: tuple[float, ...],
        label_for: Callable[[TransferItemKey], str],
        state_text: Callable[[TransferItemKey, TransferItemState], str],
        parent: FitAllQTransferDialog,
    ) -> None:
        super().__init__(parent)
        self.setObjectName("fitAllQConflictDialog")
        self.setWindowTitle("Review Settings")
        self.setWindowModality(Qt.WindowModality.WindowModal)
        self._choices: dict[TransferItemKey, tuple[QRadioButton, QRadioButton]] = {}
        layout = QVBoxLayout(self)
        title = QLabel("Other Q groups have their own settings")
        title.setObjectName("fitAllQTransferTitle")
        layout.addWidget(title)
        explanation = QLabel(
            "Some checked items differ from settings already used at other Q. "
            "Choose which to use for each."
        )
        explanation.setWordWrap(True)
        layout.addWidget(explanation)
        summary = QLabel("Q groups without their own setting use the anchor’s.")
        summary.setProperty("secondary", True)
        layout.addWidget(summary)

        content = QWidget()
        grid = QGridLayout(content)
        grid.setHorizontalSpacing(12)
        grid.setVerticalSpacing(8)
        for column, heading in enumerate(
            ("Setting", "Anchor", "Affected Q groups", "Use")
        ):
            label = QLabel(heading)
            label.setProperty("secondary", True)
            grid.addWidget(label, 0, column)
        for row, conflict in enumerate(conflicts, 1):
            key = conflict.key
            target_text = [
                f"Q = {format_number(q_values[target.group_index])}: "
                f"{state_text(key, target.own_state)}"
                for target in conflict.targets
            ]
            shown = target_text[:4]
            if len(target_text) > len(shown):
                shown.append(f"+{len(target_text) - len(shown)} more")
            targets = QLabel("\n".join(shown))
            targets.setToolTip("\n".join(target_text))
            for column, field in enumerate(
                (
                    QLabel(label_for(key)),
                    QLabel(state_text(key, conflict.anchor_state)),
                    targets,
                )
            ):
                field.setTextFormat(Qt.TextFormat.PlainText)
                field.setWordWrap(True)
                grid.addWidget(field, row, column)
            choices = QWidget()
            choice_layout = QVBoxLayout(choices)
            choice_layout.setContentsMargins(0, 0, 0, 0)
            choice_layout.setSpacing(4)
            use_anchor = QRadioButton("Use anchor")
            keep_original = QRadioButton("Keep original")
            group = QButtonGroup(choices)
            for choice in (use_anchor, keep_original):
                choice.setAccessibleName(f"{label_for(key)}: {choice.text()}")
                group.addButton(choice)
                choice_layout.addWidget(choice)
            use_anchor.setChecked(True)
            self._choices[key] = (use_anchor, keep_original)
            grid.addWidget(choices, row, 3)
        grid.setColumnStretch(2, 1)
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setWidget(content)
        layout.addWidget(scroll)
        if len(conflicts) >= 2:
            bulk = QHBoxLayout()
            for index, text in enumerate(
                ("Use anchor for all", "Keep original for all")
            ):
                button = QPushButton(text)
                button.setAutoDefault(False)
                button.clicked.connect(
                    lambda _checked=False, value=index: self._set_all(value)
                )
                bulk.addWidget(button)
            bulk.addStretch(1)
            layout.addLayout(bulk)
        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Cancel)
        cancel = buttons.button(QDialogButtonBox.StandardButton.Cancel)
        if cancel is not None:
            cancel.setAutoDefault(False)
        execute = buttons.addButton(
            "Fit to All Q", QDialogButtonBox.ButtonRole.AcceptRole
        )
        execute.setDefault(True)
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)
        width = 690
        margins = layout.contentsMargins()
        intro_height = (
            title.sizeHint().height()
            + explanation.heightForWidth(width - margins.left() - margins.right())
            + 2 * layout.spacing()
        )
        self.resize(width, min(600, content.sizeHint().height() + 140 + intro_height))
        execute.setFocus()

    def _set_all(self, index: int) -> None:
        for choices in self._choices.values():
            choices[index].setChecked(True)

    @property
    def keep_existing(self) -> frozenset[TransferItemKey]:
        return frozenset(
            key for key, (_, keep) in self._choices.items() if keep.isChecked()
        )


class FitAllQWorker(QObject):
    """Run one validated Manual continuation outside the GUI thread."""

    group_started = Signal(int, int)
    progress = Signal(int, object)
    completed = Signal(int, object)
    failed = Signal(int, object)

    def __init__(
        self,
        project: WorkflowProject,
        draft: ManualFitDraft,
        anchor_group_index: int,
        current_fit: FitResult,
        transfer_policy: MultiQConstraintTransferPolicy,
        cancel_event: Event,
        generation: int,
        *,
        fit_excluded_groups: tuple[int, ...] = (),
    ) -> None:
        super().__init__()
        self._project = project
        self._draft = draft
        self._anchor_group_index = anchor_group_index
        self._current_fit = current_fit
        self._transfer_policy = transfer_policy
        self._cancel_event = cancel_event
        self._generation = generation
        self._fit_excluded_groups = fit_excluded_groups

    @Slot()
    def run(self) -> None:
        try:
            result = fit_all_q_from_current_with_adoption(
                self._project,
                self._draft,
                anchor_group_index=self._anchor_group_index,
                current_fit=self._current_fit,
                transfer_policy=self._transfer_policy,
                fit_excluded_groups=self._fit_excluded_groups,
                cancel_requested=self._cancel_event.is_set,
                group_started_callback=lambda group: self.group_started.emit(
                    self._generation, group
                ),
                progress_callback=lambda outcome: self.progress.emit(
                    self._generation, outcome
                ),
            )
        except Exception as error:  # noqa: BLE001 - transported to the GUI thread
            self.failed.emit(self._generation, WorkerFailure.capture(error))
        else:
            self.completed.emit(self._generation, result)
