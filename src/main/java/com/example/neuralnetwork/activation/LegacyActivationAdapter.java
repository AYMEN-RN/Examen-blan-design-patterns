package com.example.neuralnetwork.activation;

import java.util.Objects;

/**
 * Pattern <b>Adapter</b> (object adapter).
 *
 * <p>Rend une ancienne {@link LegacyActivation} compatible avec la nouvelle
 * interface {@link ActivationFunction} attendue par les neurones, <b>sans
 * modifier le code original</b> du legacy.
 *
 * <p>Adaptation :
 * <ul>
 *   <li>nom de methode : {@code activate} -> {@code apply} ;</li>
 *   <li>conversion {@code double -> float} en entree ;</li>
 *   <li>conversion {@code float -> double} en sortie.</li>
 * </ul>
 *
 * <p>Le {@code Neuron} (et toute la famille Strategy) ne connait que
 * {@link ActivationFunction} ; il recoit ici un adapter.
 */
public final class LegacyActivationAdapter implements ActivationFunction {

    private final LegacyActivation legacy;

    /**
     * @param legacy ancienne activation a adapter (non null), laissee inchangee
     */
    public LegacyActivationAdapter(LegacyActivation legacy) {
        this.legacy = Objects.requireNonNull(legacy, "legacy ne peut pas etre null");
    }

    /** @return le composant legacy adapte (acces en lecture) */
    public LegacyActivation legacy() {
        return legacy;
    }

    /**
     * Adapte l'appel : convertit {@code double -> float}, delegue a
     * {@code legacy.activate(...)}, reconvertit le resultat en {@code double}.
     */
    @Override
    public double apply(double x) {
        float result = legacy.activate((float) x);
        return result;
    }
}
