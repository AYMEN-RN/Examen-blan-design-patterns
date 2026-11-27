package com.example.neuralnetwork.observer;

import java.util.ArrayList;
import java.util.List;
import java.util.Objects;
import java.util.Optional;

/**
 * Observateur concret : <b>tableau de bord</b> qui enregistre les changements
 * d'etat du reseau et peut en produire un compte rendu lisible.
 *
 * <p>Il n'affiche rien automatiquement (pas d'effet de bord sur la sortie
 * standard) : il <b>enregistre</b> les {@link NetworkEvent} et les expose via
 * {@link #history()}, {@link #lastEvent()} et {@link #report()}.
 */
public class Dashboard implements NetworkObserver {

    private final List<NetworkEvent> events = new ArrayList<>();

    @Override
    public synchronized void onStateChanged(NetworkEvent event) {
        events.add(Objects.requireNonNull(event, "event ne peut pas etre null"));
    }

    /** @return copie non modifiable des evenements recus, dans l'ordre de reception */
    public synchronized List<NetworkEvent> history() {
        return List.copyOf(events);
    }

    /** @return nombre d'evenements recus */
    public synchronized int eventCount() {
        return events.size();
    }

    /** @return dernier evenement recu, ou vide si aucun */
    public synchronized Optional<NetworkEvent> lastEvent() {
        if (events.isEmpty()) {
            return Optional.empty();
        }
        return Optional.of(events.get(events.size() - 1));
    }

    /** @return compte rendu multi-lignes des transitions enregistrees */
    public synchronized String report() {
        StringBuilder sb = new StringBuilder("Dashboard - changements d'etat du reseau");
        if (events.isEmpty()) {
            sb.append("\n  (aucun evenement)");
        } else {
            for (NetworkEvent event : events) {
                sb.append("\n  #").append(event.sequence())
                        .append(" : ").append(event.description());
            }
        }
        return sb.toString();
    }

    /** Vide l'historique (le tableau de bord reste inscrit comme observateur). */
    public synchronized void clear() {
        events.clear();
    }
}
