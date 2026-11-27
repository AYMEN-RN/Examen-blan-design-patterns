package com.example.neuralnetwork.activation;

/**
 * Fonction d'activation d'un neurone (abstraction du pattern <b>Strategy</b>).
 *
 * <p>Un neurone ne depend que de cette abstraction, jamais d'une implementation
 * concrete. Une nouvelle fonction d'activation s'ajoute en implementant cette
 * interface, sans modifier {@code Neuron} (ouverture/fermeture, SOLID).
 *
 * <p><b>Phase 1 :</b> seul {@link IdentityActivation} est fourni. La famille
 * complete (Sigmoid, ReLU, ...) et l'interchangeabilite sont introduites en
 * Phase 2. Note : une activation vectorielle par couche comme <i>SoftMax</i>
 * n'entre pas dans ce contrat {@code double -> double} par neurone.
 */
@FunctionalInterface
public interface ActivationFunction {

    /**
     * @param weightedSum somme ponderee des entrees + biais
     * @return sortie du neurone
     */
    double apply(double weightedSum);
}
