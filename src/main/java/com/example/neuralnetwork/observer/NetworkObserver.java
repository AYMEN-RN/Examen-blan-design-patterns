package com.example.neuralnetwork.observer;

/**
 * Pattern <b>Observer</b> : observateur des changements d'etat du reseau.
 *
 * <p>Un observateur s'inscrit via {@code NeuralNetwork#subscribe(NetworkObserver)}
 * et se desinscrit via {@code NeuralNetwork#unsubscribe(NetworkObserver)}. Il
 * est notifie a chaque transition reelle :
 * {@code CONSTRUCTION -> TRAINING} puis {@code TRAINING -> TRAINED}.
 *
 * <p><b>Encapsulation :</b> la notification ne transmet qu'un
 * {@link NetworkEvent} immuable, sans reference au reseau. Un observateur ne
 * peut donc ni modifier l'etat ni declencher de transition. Il ne doit pas non
 * plus supposer qu'il peut re-entrer dans le reseau : toute exception non
 * verifiee qu'il propage est isolee par le sujet afin de ne pas compromettre la
 * transition ni les autres observateurs.
 */
@FunctionalInterface
public interface NetworkObserver {

    /**
     * Appele apres qu'un changement d'etat a effectivement eu lieu.
     *
     * @param event evenement immuable (etats precedent/courant, sequence)
     */
    void onStateChanged(NetworkEvent event);
}
