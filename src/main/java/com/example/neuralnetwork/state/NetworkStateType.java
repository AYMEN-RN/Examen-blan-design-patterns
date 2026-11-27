package com.example.neuralnetwork.state;

/**
 * Type d'etat du reseau.
 *
 * <p>Cycle de vie : {@code CONSTRUCTION -> TRAINING -> TRAINED}.
 */
public enum NetworkStateType {

    /** Construction : on assemble couches/connexions ; pas d'entrainement ni de prediction. */
    CONSTRUCTION,

    /** Training : entrainement en cours ; pas de prediction. */
    TRAINING,

    /** Trained : entrainement termine ; prediction autorisee. */
    TRAINED
}
