package com.example.neuralnetwork.observer;

import com.example.neuralnetwork.state.NetworkStateType;

import java.util.Objects;

/**
 * Evenement immuable decrivant un <b>changement d'etat</b> du reseau.
 *
 * <p><b>Encapsulation :</b> cet objet ne contient <b>aucune reference</b> vers
 * le {@code NeuralNetwork}. Un observateur ne peut donc pas declencher de
 * transition ni modifier l'etat : il ne recoit qu'une information en lecture
 * seule (etats precedent/courant + numero de sequence).
 *
 * @param previous etat avant la transition (non null)
 * @param current  etat apres la transition (non null, different de {@code previous})
 * @param sequence numero d'evenement, croissant a partir de 1, propre au reseau
 */
public record NetworkEvent(NetworkStateType previous, NetworkStateType current, long sequence) {

    public NetworkEvent {
        Objects.requireNonNull(previous, "previous ne peut pas etre null");
        Objects.requireNonNull(current, "current ne peut pas etre null");
        if (previous == current) {
            throw new IllegalArgumentException(
                    "Un evenement doit representer un changement : " + previous + " -> " + current);
        }
        if (sequence < 1) {
            throw new IllegalArgumentException("sequence doit etre >= 1 : " + sequence);
        }
    }

    /** @return description lisible, ex. {@code CONSTRUCTION -> TRAINING} */
    public String description() {
        return previous + " -> " + current;
    }

    @Override
    public String toString() {
        return "#" + sequence + " " + description();
    }
}
